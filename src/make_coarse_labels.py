import pandas as pd
import argparse

MAP = {
    # EPS
    "EPS_UNDERVOLT": "EPS_POWER",
    "EPS_MPPT_CFG": "EPS_POWER",
    "EPS_REG_OSC": "EPS_POWER",
    "EPS_BATT_HOT": "EPS_THERMAL",
    "EPS_PANEL_SHADOW": "EPS_POWER",
    "EPS_LOAD_INRUSH": "EPS_POWER",
    "EPS_SEL": "EPS_RAD",
    "EPS_COLD_CAPACITY": "EPS_THERMAL",
    "EPS_THRESH_BAD": "EPS_POWER",
    "EPS_TM_DROPOUT": "EPS_TELEM",

    # COMMS
    "COMMS_NO_SIGNAL": "COMMS_LINK",
    "COMMS_DEPLOY_FAIL": "COMMS_DEPLOY",
    "COMMS_EMI_RX": "COMMS_INTERF",
    "COMMS_PA_HOT": "COMMS_THERMAL",
    "COMMS_DOPPLER": "COMMS_LINK",
    "COMMS_CFG_MISMATCH": "COMMS_CFG",
    "COMMS_VSWR": "COMMS_RF_PATH",
    "COMMS_CONGESTION": "COMMS_LINK",
    "COMMS_GS_GAP": "COMMS_GS",
    "COMMS_FW_HANG": "COMMS_SW",

    # OBC
    "OBC_BOOT_LOOP": "OBC_POWER_BOOT",
    "OBC_WDT_FAIL": "OBC_SW",
    "OBC_SEU_CFG": "OBC_RAD",
    "OBC_TIME_DRIFT": "OBC_TIME",
    "OBC_CPU_SAT": "OBC_PERF",
    "OBC_OTA_BRICK": "OBC_SW",
    "OBC_FS_WEAR": "OBC_STORAGE",
    "OBC_I2C_LOCK": "OBC_BUS",
    "OBC_MEM_LEAK": "OBC_SW",
    "OBC_PLL_FAULT": "OBC_CLOCK",

    # ADCS
    "ADCS_NO_DETUMBLE": "ADCS_CTRL",
    "ADCS_RW_SAT": "ADCS_ACTUATOR",
    "ADCS_STRK_LOST": "ADCS_SENSORS",
    "ADCS_ALIGN_ERR": "ADCS_SENSORS",
    "ADCS_GYRO_BIAS": "ADCS_SENSORS",
    "ADCS_MAG_INT": "ADCS_SENSORS",
    "ADCS_ACT_DRV": "ADCS_ACTUATOR",
    "ADCS_IMU_DROP": "ADCS_BUS",
    "ADCS_GAIN_UNSTABLE": "ADCS_CTRL",
    "ADCS_SUN_BLIND": "ADCS_SENSORS",

    # THERMAL
    "THERM_COLD_SURV": "THERM_CTRL",
    "THERM_BATT_HOT": "THERM_BATT",
    "THERM_PAYLOAD_HOT": "THERM_PAYLOAD",
    "THERM_PA_HOT": "THERM_COMMS",
    "THERM_GRADIENTS": "THERM_CTRL",
    "THERM_CTRL_OSC": "THERM_CTRL",
    "THERM_RAD_BLOCK": "THERM_CTRL",
    "THERM_FOGGING": "THERM_PAYLOAD",
    "THERM_SENSOR_FAIL": "THERM_SENSORS",
    "THERM_TID_DRIFT": "THERM_SENSORS",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="data/failures.csv")
    ap.add_argument("--out_csv", default="data/failures_coarse.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if "FailureLabel" not in df.columns:
        raise SystemExit("CSV missing FailureLabel")
    df["CoarseLabel"] = df["FailureLabel"].map(MAP).fillna("OTHER")
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {args.out_csv} with CoarseLabel; value counts:")
    print(df["CoarseLabel"].value_counts().sort_values())

if __name__ == "__main__":
    main()
