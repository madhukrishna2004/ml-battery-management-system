# Optional physical demonstration (low-voltage, single cell)

The software simulation is fully demonstrable **without any hardware**. This extension is optional.

## Safety rules (mandatory)
* Use **one** 18650 cell **with a protection circuit (PCM/BMS board)**, or a small pre-protected pack.
  Never use an unprotected cell or bypass the protection.
* **Never** connect the experiment to a high-voltage EV pack or any multi-cell high-voltage system.
* Charge only with a current-limited, CC-CV Li-ion charger module (e.g. a TP4056 board *with*
  protection) or a current-limited bench supply set to 4.20 V and ≤ 0.5C.
* Discharge through a fixed power resistor or an electronic load with a fuse in series. Keep the
  current ≤ 1C.
* Work on a non-flammable surface, never leave a cell charging unattended, and stop immediately if a
  cell gets hot, swells or smells. Work under supervision of the laboratory in-charge.

## Suggested setup
| Item | Purpose |
|---|---|
| ESP32 or Arduino Uno | Reads sensors, streams CSV over USB serial |
| INA219 or INA226 module | Bus voltage and shunt current (I²C) |
| DS18B20 or 10 kΩ NTC taped to the cell | Cell temperature |
| Protected 18650 + holder, fuse, power resistor | Device under test and load |

## Data path
The microcontroller prints one line per second: `time_s,voltage,current,temperature`. A small Python
script (e.g. using `pyserial`) appends `cell_id` and `cycle_type` and saves a CSV in the project's
standard schema. That CSV can then be uploaded on the dashboard's **Battery data → Upload** tab,
where the trained models estimate SOC. Note that the models were trained on NASA cells, so a
different cell will show some model mismatch.
