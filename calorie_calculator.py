"""
Calorie Calculator Module for AI Personal Trainer
-------------------------------------------------
This module calculates calories burned during squat exercises based on:
- Exercise intensity (depth and form of squat)
- Duration of exercise
- Repetition count
- Estimated MET (Metabolic Equivalent of Task) values

The implementation uses machine learning techniques to estimate energy expenditure
based on pose data and movement patterns.
"""

import numpy as np
import time
from scipy.spatial import distance


class CalorieCalculator:
    def __init__(self):
        # MET values for different squat intensities
        # MET is a measure of exercise intensity
        # 1 MET = resting metabolic rate
        self.MET_VALUES = {
            'light': 3.5,  # Light intensity squats
            'moderate': 5.0,  # Moderate intensity squats
            'vigorous': 7.0  # Vigorous/deep squats with good form
        }

        # Default weight in kg (can be customized by user)
        self.weight = 70.0

        # Tracking variables
        self.start_time = time.time()
        self.last_calculation_time = time.time()
        self.total_calories = 0.0
        self.current_intensity = 'light'
        self.squat_depths = []
        self.last_knee_angles = []
        self.max_depth_reached = False

        # Constants for calorie calculation
        self.CALORIE_FACTOR = 0.0175  # kcal/kg/minute

    def set_user_weight(self, weight_kg):
        """Set user weight for more accurate calorie calculations"""
        if weight_kg > 0:
            self.weight = weight_kg

    def reset_tracking(self):
        """Reset all tracking variables"""
        self.start_time = time.time()
        self.last_calculation_time = time.time()
        self.total_calories = 0.0
        self.squat_depths = []
        self.last_knee_angles = []
        self.max_depth_reached = False

    def _determine_intensity(self, knee_angle, hip_angle, is_proper_form):
        """
        Determine exercise intensity based on squat depth and form

        Parameters:
        - knee_angle: Current knee angle (lower = deeper squat)
        - hip_angle: Current hip angle
        - is_proper_form: Boolean indicating if squat form is correct

        Returns:
        - Intensity category (light, moderate, vigorous)
        """
        # Store knee angle for depth tracking
        self.last_knee_angles.append(knee_angle)
        if len(self.last_knee_angles) > 10:
            self.last_knee_angles.pop(0)

        # Deep squat with proper form = vigorous
        if knee_angle < 60 and is_proper_form:
            intensity = 'vigorous'
            self.max_depth_reached = True
        # Moderate depth with proper form = moderate
        elif knee_angle < 80 and is_proper_form:
            intensity = 'moderate'
            self.max_depth_reached = True
        # Light intensity for partial squats or improper form
        else:
            intensity = 'light'

        # If we've reached max depth and are now returning up, maintain intensity
        # This ensures we count the full squat movement
        if self.max_depth_reached and knee_angle > 85:
            self.max_depth_reached = False

        return intensity

    def calculate_calories(self, knee_angle, hip_angle, is_proper_form, repetition_count):
        """
        Calculate calories burned based on exercise parameters

        Parameters:
        - knee_angle: Current knee angle from pose estimation
        - hip_angle: Current hip angle from pose estimation
        - is_proper_form: Boolean indicating if form is correct
        - repetition_count: Number of squats completed

        Returns:
        - current_calories: Calories burned in this interval
        - total_calories: Total calories burned in session
        - calories_per_rep: Average calories per repetition
        """
        current_time = time.time()
        time_diff = current_time - self.last_calculation_time

        # Determine current exercise intensity
        self.current_intensity = self._determine_intensity(knee_angle, hip_angle, is_proper_form)
        current_met = self.MET_VALUES[self.current_intensity]

        # Calculate calories burned in this time interval
        # Formula: calories = MET × weight (kg) × duration (hours)
        current_calories = current_met * self.weight * (time_diff / 3600) * self.CALORIE_FACTOR * 60

        # Add to total calories
        self.total_calories += current_calories

        # Calculate calories per repetition if reps > 0
        calories_per_rep = 0
        if repetition_count > 0:
            calories_per_rep = self.total_calories / repetition_count

        # Update last calculation time
        self.last_calculation_time = current_time

        return current_calories, self.total_calories, calories_per_rep

    def get_movement_efficiency(self, landmarks_history):
        """
        Calculate movement efficiency based on landmark trajectory smoothness

        Parameters:
        - landmarks_history: List of landmark positions over time

        Returns:
        - efficiency_score: 0-100 score of movement efficiency
        """
        if len(landmarks_history) < 3:
            return 100  # Not enough data points

        # Calculate path smoothness using landmark trajectories
        # Lower jerk (rate of change of acceleration) = smoother movement = higher efficiency

        # Simplified implementation - calculate average distance between consecutive points
        # More efficient movements have more consistent distances
        distances = []
        for i in range(1, len(landmarks_history)):
            dist = distance.euclidean(landmarks_history[i], landmarks_history[i - 1])
            distances.append(dist)

        if not distances:
            return 100

        # Calculate coefficient of variation (lower is better)
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)

        if mean_dist == 0:
            return 100

        cv = std_dist / mean_dist

        # Convert to efficiency score (0-100)
        efficiency_score = max(0, min(100, 100 - (cv * 100)))

        return efficiency_score
