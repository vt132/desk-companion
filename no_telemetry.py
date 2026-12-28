"""Turns off OpenVINO's usage reporting by setting OPENVINO_TELEMETRY_OPTOUT=1.

Importing openvino sends one event to google-analytics.com unless that variable is "1" at import time,
so this module must be imported before openvino.
"""
import os

os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
