# config.py
"""Конфигурация проекта"""
import os

# Пути
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# GCloud настройки
GCLOUD_PROJECT = "nutrition5k-analysis"
NUTRITION5K_PROJECT = "nutrition5k"