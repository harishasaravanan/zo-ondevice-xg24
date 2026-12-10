# Zero-order on-device learning on xG24 (EFR32MG24B210, PK6009A)

## PC
- `python3 sim/baseline.py` trains the float models.
- `cd sim && python3 export.py N` writes `firmware/data/zo_data.h` for seed N (0-4).

## Board
1. Simplicity SDK 2025.6.3, GNU ARM 12.2.1; create the MVP math demo project.
2. Add IO Stream: EUSART (instance `vcom`) and Retarget STDIO, with linker flag `-u _printf_float`.
3. Set VCOM flow control to None.
4. Copy `firmware/zo_train/*` and one `firmware/data/zo_data*.h` (renamed `zo_data.h`) into the project.
5. Set `ZSEED` in `app.c` to the data seed.
6. Build, flash, read VCOM at 115200.

## Modes
Default `app.c` is FP16 ZO. For others, add the include on the line before `double unchanged = 0.0;`:
`grad.inc`, `exact.inc`, `r3int8.inc`, `int8.inc`, `hybrid.inc`, `r5.inc`.

Results: `docs/device_checks.md` and `*.log`.
