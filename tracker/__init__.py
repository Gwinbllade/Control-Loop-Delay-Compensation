"""Object tracking system with a pan-tilt camera.

Pipeline: Camera -> Detector -> Predictor -> PanTiltController -> ServoDriver
Each stage has an abstract interface, so implementations can be swapped independently.
"""
