# Web LiDAR test

A technology test for Aroomy's AR: an in-browser depth model (Depth Anything V2 Small, Apache-2.0, run with Transformers.js on WebGPU) turns camera frames into metric points, using the phone's tilt, a set phone height and the floor as the reference, and sorts them into floor, wall, ceiling and furniture.

- `phone.html`: live camera, distance at the crosshair
- `photo.html`: one photo, phone tilt estimated from the picture, tap to measure

The runtime loads from jsDelivr. The model (`models/`, Apache-2.0, see its LICENSE.txt) loads from this repo through jsDelivr, then GitHub Pages, then Hugging Face, whichever opens first: huggingface.co does not open in mainland China.
