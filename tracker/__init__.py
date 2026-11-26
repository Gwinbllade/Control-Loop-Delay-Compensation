"""Система трекінгу об'єкта pan-tilt камерою.

Конвеєр: Camera -> Detector -> Predictor -> PanTiltController -> ServoDriver
Кожен етап має абстрактний інтерфейс, тому реалізації можна міняти незалежно.
"""
