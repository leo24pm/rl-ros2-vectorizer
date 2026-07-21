#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
import numpy as np

class SimpleRLBridge(Node):
    def __init__(self):
        super().__init__('simple_rl_bridge')
        
        # Publisher for robot velocity actions
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # Subscriber for environment states (e.g., LiDAR scan)
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )
        
        # RL variables
        self.current_state = np.zeros(5) # Simplified state space (e.g., 5 sector bins)
        self.episode_step = 0
        self.max_steps = 100
        
        # Set a timer for the RL training/execution step loop (e.g., 10 Hz)
        self.timer = self.create_timer(0.1, self.rl_step)
        self.get_logger().info("RL Bridge Node has been initialized.")

    def scan_callback(self, msg: LaserScan):
        """Process incoming sensor data to form the RL state observation."""
        # For simplicity, divide 360/ranges into 5 regional minimum distance bins
        ranges = np.array(msg.ranges)
        ranges[np.isinf(ranges)] = msg.range_max
        self.current_state = np.array_split(ranges, 5)
        self.current_state = [np.min(sector) for sector in self.current_state]

    def choose_action(self, state):
        """A dummy policy: Move forward if path is clear, else turn."""
        action = Twist()
        if state[2] > 1.0: # Front sensor check
            action.linear.x = 0.5  # Move forward
            action.angular.z = 0.0
        else:
            action.linear.x = 0.0
            action.angular.z = 1.0 # Turn away
        return action

    def compute_reward(self, state):
        """Calculate reward based on current state (e.g., distance to obstacles)."""
        # Simple reward: Higher reward for keeping forward space clear, penalty for crashing
        min_obstacle_dist = min(state)
        if min_obstacle_dist < 0.2:
            return -100.0, True  # Terminal state (Collision)
        return float(min_obstacle_dist), False

    def rl_step(self):
        """The core RL loop executed at every time step."""
        self.episode_step += 1

        # 1. Select Action based on current policy/agent
        action_cmd = self.choose_action(self.current_state)
        
        # 2. Execute Action in simulation/environment
        self.publisher_.publish(action_cmd)

        # 3. Compute Reward and check if episode is done
        reward, done = self.compute_reward(self.current_state)

        self.get_logger().info(
            f"Step: {self.episode_step} | Action LinX: {action_cmd.linear.x:.2f} | "
            f"Reward: {reward:.2f} | Done: {done}"
        )

        # 4. Handle Episode Termination / Reset Logic
        if done or self.episode_step >= self.max_steps:
            self.get_logger().info("Episode finished. Resetting environment...")
            self.reset_environment()

    def reset_environment(self):
        """Reset environment variables and stop the robot."""
        # Stop the robot
        stop_cmd = Twist()
        self.publisher_.publish(stop_cmd)
        
        self.episode_step = 0
        # Note: In a complete setup, you would call a Gazebo/Ignition service here 
        # to physically teleport the robot back to the starting line.

def main(args=None):
    rclpy.init(args=args)
    node = SimpleRLBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()