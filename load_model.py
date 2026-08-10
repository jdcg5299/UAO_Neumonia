#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
load_model.py

Carga el modelo de red neuronal convolucional previamente entrenado
('WilhemNet86.h5') que se usa para clasificar las radiografías.
"""

import tensorflow as tf


def model_fun():
    """Carga y retorna el modelo entrenado desde el archivo .h5"""
    model = tf.keras.models.load_model("conv_MLP_84.h5", compile=False)
    return model
