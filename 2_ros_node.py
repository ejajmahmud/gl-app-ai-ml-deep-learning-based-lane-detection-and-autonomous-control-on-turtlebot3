#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image  # Using raw Image messages
from geometry_msgs.msg import Twist
import cv2
import numpy as np
import onnxruntime as ort
from cv_bridge import CvBridge, CvBridgeError

# Initialize ROS node, CvBridge, and publisher for velocity commands
rospy.init_node('onnx_lane_follower')
bridge = CvBridge()
cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

# Load the ONNX model with ONNX Runtime
onnx_model_path = "deeplabv3_lan_006.onnx"
ort_session = ort.InferenceSession(onnx_model_path)
print("ONNX model loaded successfully on robot!")

# Parameters for lane following
Kp = 0.005  # Proportional gain for steering

# Dynamic speed control parameters (tuned for slower movement)
max_speed = 0.1         # Maximum linear speed when error is minimal
min_speed = 0.05        # Minimum linear speed when error is high
speed_drop_factor = 0.001  # How quickly speed drops with increasing error

def preprocess_frame(cv_image):
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    # Resize to model input size (512x512)
    image_resized = cv2.resize(image_rgb, (512, 512))
    # Convert to float32 and scale to [0, 1]
    image_norm = image_resized.astype(np.float32) / 255.0
    # Rearrange to [1, C, H, W]
    image_tensor = np.transpose(image_norm, (2, 0, 1))[None, ...]
    return image_tensor

def predict_lane(image_tensor):
    ort_inputs = {"input": image_tensor}
    ort_outs = ort_session.run(None, ort_inputs)
    # Assuming the model output is [1, 1, 512, 512]
    output = ort_outs[0]
    # Apply sigmoid and threshold to obtain a binary mask
    mask = 1 / (1 + np.exp(-output))
    mask_binary = (mask[0, 0] > 0.5).astype(np.uint8) * 255
    return mask_binary

def compute_lane_center(mask):
    # Compute lane center from the bottom part of the mask
    h, w = mask.shape
    bottom_mask = mask[int(0.8 * h):, :]
    indices = np.where(bottom_mask > 0)
    if indices[1].size == 0:
        return w // 2
    return int(np.mean(indices[1]))

def process_image(msg):
    try:
        # Convert ROS Image message to a cv2 image
        cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    except CvBridgeError as e:
        rospy.logerr("CvBridge Error: {}".format(e))
        return

    # Preprocess the frame for ONNX inference
    image_tensor = preprocess_frame(cv_image)
    mask = predict_lane(image_tensor)
    
    # Resize mask back to original image size if needed
    original_h, original_w = cv_image.shape[:2]
    mask_resized = cv2.resize(mask, (original_w, original_h))
    
    # Compute the lane center from the mask
    lane_center = compute_lane_center(mask_resized)
    image_center = original_w // 2
    error = lane_center - image_center

    # Dynamic speed control: reduce speed when error is large
    abs_error = abs(error)
    dynamic_speed = max(min_speed, max_speed - speed_drop_factor * abs_error)

    # Create a proportional controller for steering
    twist = Twist()
    twist.linear.x = dynamic_speed
    twist.angular.z = -Kp * error  # Negative sign: adjust as needed
    cmd_pub.publish(twist)
    
    # (Optional) Visualization for debugging
    lane_overlay = np.zeros_like(cv_image)
    lane_overlay[:, :, 1] = mask_resized  # Green channel overlay
    combined = cv2.addWeighted(cv_image, 1, lane_overlay, 0.5, 0)
    cv2.imshow("Lane Detection", combined)
    cv2.waitKey(1)

def main():
    # Subscribe to the raw image topic
    rospy.Subscriber('/camera/image', Image, process_image)
    rospy.loginfo("ONNX lane follower node started.")
    rospy.spin()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
