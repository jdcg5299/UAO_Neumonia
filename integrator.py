#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
integrator.py

Módulo que integra los demás scripts (preprocess_img, load_model, grad_cam)
y retorna solamente lo necesario para visualizar en la interfaz gráfica:
la clase predicha, la probabilidad y la imagen con el heatmap de Grad-CAM.
"""

import numpy as np

from preprocess_img import preprocess
from load_model import model_fun
from grad_cam import grad_cam


def predict(array):
    """Recibe el arreglo de la imagen y retorna (label, probabilidad, heatmap)"""
    #   1. preprocesar la imagen: retorna la imagen en formato de batch
    batch_array_img = preprocess(array)

    #   2. cargar el modelo y predecir
    model = model_fun()
    prediction = np.argmax(model.predict(batch_array_img))
    proba = np.max(model.predict(batch_array_img)) * 100

    label = ""
    if prediction == 0:
        label = "bacteriana"
    if prediction == 1:
        label = "normal"
    if prediction == 2:
        label = "viral"

    #   3. generar el Grad-CAM: retorna la imagen con el heatmap superpuesto
    heatmap = grad_cam(array)

    return (label, proba, heatmap)
