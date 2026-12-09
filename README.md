# Web LiDAR test

A technology test for Aroomy's AR: an in-browser depth model (Depth Anything V2 Small, Apache-2.0, run with Transformers.js on WebGPU) turns camera frames into metric points, using the phone's tilt, a set phone height and the floor as the reference, and sorts them into floor, wall, ceiling and furniture.

- `phone.html`: live camera, distance at the crosshair
- `photo.html`: one photo, phone tilt estimated from the picture, tap to measure

The model and runtime load from jsDelivr and Hugging Face (or hf-mirror.com).
