#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist, Pose2D
from sensor_msgs.msg import Range
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion

from evry_project_plugins.srv import DistanceToFlag


class Robot:
    def __init__(self, robot_name):
        """Constructor of the class Robot.
        Creates the required ROS publishers and subscribers and initializes state variables.
        """
        self.speed = 0.0
        self.angle = 0.0
        self.sonar = 0.0  # Front ultrasonic sensor reading (m)
        self.x, self.y = 0.0, 0.0  # Robot planar coordinates (m)
        self.yaw = 0.0  # Robot heading angle (rad)
        self.pose_received = False
        self.robot_name = robot_name

        # Subscribers and publisher
        rospy.Subscriber(self.robot_name + "/sensor/sonar_front",
                         Range, self.callbackSonar)
        rospy.Subscriber(self.robot_name + "/odom",
                         Odometry, self.callbackPose)
        self.cmd_vel_pub = rospy.Publisher(
            self.robot_name + "/cmd_vel", Twist, queue_size=1)

    def callbackSonar(self, msg):
        """Callback receiving range measurements from the front ultrasonic sensor."""
        self.sonar = msg.range

    def get_sonar(self):
        """Return the latest front sonar distance (m)."""
        return self.sonar

    def callbackPose(self, msg):
        """Callback receiving odometry (position and orientation) from Gazebo."""
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        quaternion = msg.pose.pose.orientation
        quaternion_list = [quaternion.x,
                           quaternion.y, quaternion.z, quaternion.w]
        _, _, yaw = euler_from_quaternion(quaternion_list)
        self.yaw = yaw
        self.pose_received = True

    def get_robot_pose(self):
        """Return the robot's current pose (x, y, yaw)."""
        return self.x, self.y, self.yaw

    def constraint(self, val, min=-2.0, max=2.0):
        """Clamp a velocity command inside [min, max]."""
        # DO NOT TOUCH
        if val < min:
            return min
        if val > max:
            return max
        return val

    def set_speed_angle(self, linear, angular):
        """Publish constrained linear and angular velocity commands on /cmd_vel."""
        cmd_vel = Twist()
        cmd_vel.linear.x = self.constraint(linear)
        cmd_vel.angular.z = self.constraint(angular, min=-1, max=1)
        self.cmd_vel_pub.publish(cmd_vel)

    def getDistanceToFlag(self):
        """Query the /distanceToFlag service for the Euclidean distance to this robot's flag."""
        rospy.wait_for_service('/distanceToFlag')
        try:
            service = rospy.ServiceProxy('/distanceToFlag', DistanceToFlag)
            pose = Pose2D()
            pose.x = self.x
            pose.y = self.y
            result = service(pose, int(self.robot_name[-1]))
            return result.distance
        except rospy.ServiceException as e:
            print("Service call failed: %s" % e)


def run_demo():
    """Main control loop (TP1 Q7: PID controller with conditional anti-windup)."""
    robot_name = rospy.get_param("~robot_name")
    robot = Robot(robot_name)
    print(f"Robot : {robot_name} is starting..")

    # Wait briefly for the first /odom message so the initial (0, 0) pose
    # does not create a false 30 m -> 60 m jump in the derivative term.
    while not rospy.is_shutdown() and not robot.pose_received:
        rospy.sleep(0.1)

    # PID controller parameters (tuned for 2 Hz loop and 2.0 m/s max speed)
    Kp = 0.45
    Ki = 0.01
    Kd = 0.12
    stop_tolerance = 0.40       # Stop within 0.40 m of the flag
    sonar_safe_dist = 2.0       # Halt if an obstacle is closer than 2.0 m
    anti_windup_zone = 5.0      # Only accumulate integral inside final 5.0 m
    integral_limit = 2.0

    integral = 0.0
    prev_distance = None
    prev_time = rospy.get_time()
    start_time = prev_time
    reached = False

    while not rospy.is_shutdown():
        velocity = 0.0
        angle = 0.0

        now = rospy.get_time()
        dt = now - prev_time if (now - prev_time) > 1e-3 else 0.5
        prev_time = now
        elapsed = now - start_time

        distance = float(robot.getDistanceToFlag())
        sonar_dist = robot.get_sonar()

        if prev_distance is None:
            prev_distance = distance

        # Derivative of the distance error (negative while approaching the flag)
        derivative = (distance - prev_distance) / dt

        # Conditional integration with clamping to prevent integral windup
        if not reached and distance < anti_windup_zone:
            integral += distance * dt
            integral = max(-integral_limit, min(integral_limit, integral))

        # Flag reached if within stop tolerance or if distance begins increasing near target
        if distance <= stop_tolerance or (distance < 2.0 and distance > prev_distance + 0.02):
            reached = True

        # Compute constrained linear velocity when path ahead is clear
        if not reached and sonar_dist > sonar_safe_dist:
            raw_vel = Kp * distance + Ki * integral + Kd * derivative
            velocity = robot.constraint(raw_vel, min=-2.0, max=2.0)

        print(
            f"t = {elapsed:5.1f} s | {robot_name} distance = {distance:5.2f} m | "
            f"sonar = {sonar_dist:4.2f} m | velocity = {velocity:4.2f} m/s"
        )
        prev_distance = distance

        # Publish the constrained velocity command (DO NOT TOUCH)
        robot.set_speed_angle(velocity, angle)
        rospy.sleep(0.5)


if __name__ == "__main__":
    print("Running ROS..")
    rospy.init_node("Controller", anonymous=True)
    run_demo()
