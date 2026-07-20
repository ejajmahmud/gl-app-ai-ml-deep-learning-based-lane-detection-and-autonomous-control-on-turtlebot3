This project implements a deep learning–based lane detection system deployed on a TurtleBot3 (TB3) for real-time autonomous navigation. A convolutional neural network trained for lane segmentation is integrated into a ROS 2 pipeline, where live camera data is processed to estimate lane position and generate velocity commands for robot control.

The project demonstrates:

End-to-end ML-to-robot deployment

Transfer learning for lane detection

Model optimization and deployment on resource-constrained robotic hardware

Integration of computer vision, deep learning, and ROS 2 control

The trained Keras model (.h5) is converted to TensorFlow Lite for efficient inference on embedded systems. A custom ROS 2 node performs image preprocessing, inference, post-processing, and motion control, enabling the TurtleBot3 to follow lanes autonomously in a structured environment.

This repository is intended as a portfolio project showcasing applied robotics, perception, and AI engineering skills relevant to autonomous systems and robotics internships.

Requirements
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.5.0.66
numpy>=1.19.0
matplotlib>=3.4.0
onnxruntime>=1.8.0
albumentations>=1.0.0
git+https://github.com/facebookresearch/segment-anything.git

NOTE:
The Segment Anything (SAM) repository is cloned via the line above.
However, you must manually download the SAM model weights (e.g., SAM.pth)
from the official repository releases or website, and place them in your project directory.
The SAM model weights were downloaded from the official Facebook Public Files. The ViT-H model, use this link:

https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth



Linux (Ubuntu)