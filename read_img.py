#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
read_img.py

Lee la imagen (formato DICOM o JPG/PNG) para visualizarla en la interfaz
gráfica y la convierte a un arreglo de numpy para su preprocesamiento.
"""

import numpy as np
import cv2
import pydicom as dicom
from PIL import Image


def read_dicom_file(path):
    """Lee un archivo DICOM y retorna el arreglo RGB + la imagen para mostrar"""
    img = dicom.dcmread(path)
    img_array = img.pixel_array
    img2show = Image.fromarray(img_array)
    img2 = img_array.astype(float)
    img2 = (np.maximum(img2, 0) / img2.max()) * 255.0
    img2 = np.uint8(img2)
    img_RGB = cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)
    return img_RGB, img2show


def read_jpg_file(path):
    """Lee un archivo JPG/PNG y retorna el arreglo + la imagen para mostrar"""
    img = cv2.imread(path)
    img_array = np.asarray(img)
    img2show = Image.fromarray(img_array)
    img2 = img_array.astype(float)
    img2 = (np.maximum(img2, 0) / img2.max()) * 255.0
    img2 = np.uint8(img2)
    return img2, img2show
