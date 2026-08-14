import numpy as np
import pandas as pd

# ============================================================
# FEATURE ENGINEERING
# ============================================================

def feature_engineering(df):
        df = df.copy()

        # ============================================================
        #  BOOLEAN -> INTEGER
        # ============================================================
        bool_cols = df.select_dtypes(
            include="bool"
        ).columns

        df[bool_cols] = df[bool_cols].astype(int)
        # ----------------------------------------------------
        # 1. Polynomial features
        # ----------------------------------------------------

        df["curvature_squared"] = (
            df["curvature"] ** 2
        )

        df["curvature_cubed"] = (
            df["curvature"] ** 3
        )

        df["speed_squared"] = (
            df["speed_limit"] ** 2
        )


        # ----------------------------------------------------
        # 2. Binning
        # ----------------------------------------------------

        df["speed_category"] = pd.cut(
            df["speed_limit"],
            bins=[0, 30, 50, 100],
            labels=[0, 1, 2],
            include_lowest=True
        )


        # ----------------------------------------------------
        # 3. Interaction features
        # ----------------------------------------------------

        df["speed_curvature"] = (
            df["speed_limit"] *
            df["curvature"]
        )

        df["lanes_curvature"] = (
            df["num_lanes"] *
            df["curvature"]
        )

        df["speed_lanes"] = (
            df["speed_limit"] *
            df["num_lanes"]
        )

        df["accidents_curvature"] = (
            df["num_reported_accidents"] *
            df["curvature"]
        )

        df["accidents_speed"] = (
            df["num_reported_accidents"] *
            df["speed_limit"]
        )


        # ----------------------------------------------------
        # 4. Risk combinations
        # ----------------------------------------------------

        df["high_risk_combo"] = (
            (df["curvature"] > 0.5) &
            (df["speed_limit"] >= 60)
        ).astype(int)


        df["weather_lighting_risk"] = (
            df["weather"].isin(
                ["foggy", "rainy"]
            ) &
            df["lighting"].isin(
                ["dim", "night"]
            )
        ).astype(int)


        # ----------------------------------------------------
        # 5. Categorical flags
        # ----------------------------------------------------

        df["is_night"] = (
            df["lighting"] == "night"
        ).astype(int)

        df["is_bad_weather"] = (
            df["weather"].isin(
                ["foggy", "rainy"]
            )
        ).astype(int)

        df["is_highway"] = (
            df["road_type"] == "highway"
        ).astype(int)

        df["is_urban"] = (
            df["road_type"] == "urban"
        ).astype(int)


        # ----------------------------------------------------
        # 6. Time features
        # ----------------------------------------------------

        df["is_peak_time"] = (
            df["time_of_day"].isin(
                ["morning", "evening"]
            )
        ).astype(int)

        df["is_weekend"] = (
            df["holiday"]
        ).astype(int)


        # ----------------------------------------------------
        # 7. Safety score
        # ----------------------------------------------------

        df["safety_score"] = (
            df["road_signs_present"].astype(int) * 2
            + (df["lighting"] == "daylight").astype(int)
            + (df["weather"] == "clear").astype(int)
        )


        # ----------------------------------------------------
        # 8. Danger score
        # ----------------------------------------------------

        df["danger_score"] = (
            (df["curvature"] > 0.6).astype(int)
            + (df["speed_limit"] >= 60).astype(int)
            + df["is_bad_weather"]
            + df["is_night"]
            + (
                df["num_reported_accidents"] >= 2
            ).astype(int)
        )


        # ----------------------------------------------------
        # 9. Ratio features
        # ----------------------------------------------------

        df["accidents_per_lane"] = (
            df["num_reported_accidents"] /
            (df["num_lanes"] + 1)
        )

        df["risk_intensity"] = (
            df["curvature"] *
            df["speed_limit"] /
            50
        )


        # ----------------------------------------------------
        # 10. Log transform
        # ----------------------------------------------------

        df["log_curvature"] = np.log1p(
            df["curvature"]
        )


        # ----------------------------------------------------
        # 11. Meta features
        # ----------------------------------------------------

        df["meta_curvature"] = (
            0.3 * df["curvature"]
        )

        df["meta_night"] = (
            0.2 *
            (df["lighting"] == "night").astype(int)
        )

        df["meta_weather"] = (
            0.1 *
            (df["weather"] != "clear").astype(int)
        )

        df["meta_speed"] = (
            0.2 *
            (df["speed_limit"] >= 60).astype(int)
        )

        df["meta_accidents"] = (
            0.1 *
            (df["num_reported_accidents"] > 2).astype(int)
        )


        df["meta"] = (
            0.3 * df["curvature"]
            + 0.2 *
            (df["lighting"] == "night").astype(int)
            + 0.1 *
            (df["weather"] != "clear").astype(int)
            + 0.2 *
            (df["speed_limit"] >= 60).astype(int)
            + 0.1 *
            (df["num_reported_accidents"] > 2).astype(int)
        )

        
        return df