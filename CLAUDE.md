# pyboost: secuencias carotídeas a 0.55T

Secuencias BOOST (sangre negra) y MRA (sangre brillante) en PyPulseq. Detalle
en `README_pypulseq.md`. `RR_sim.jl` es la referencia en KomaMRI.

## Entorno

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Antes de dar un cambio por terminado, usa la skill `/verify`.

## Reglas

- Nunca digas que el SAR está comprobado: solo se calcula B1+rms y B1 máximo
  (`pyboost/safety.py`). El PNS tampoco se comprueba.
- No regeneres los archivos de `seq/` sin preguntar.
- Los límites de `pyboost/system.py` (26 mT/m, 45 T/m/s) son un perfil tipo
  Free.Max. Hay que confirmarlos con el escáner real.
- No subas datos de pacientes ni imágenes identificables: el repositorio es público.

## Cosas que no se ven en el código

- MRzero no respeta la selectividad en frecuencia del FatSat (también invierte
  el agua). Con FatSat, confirma los resultados en KomaMRI.
- El TI de BOOST incluye el spoiler posterior a la inversión, como en `RR_sim.jl`.
  `seq/boost_carotid_055T.seq` es anterior a esa corrección, así que `/verify`
  lo marca como `DISTINTA`.
- La MRA con `use_inversion=True` no tiene el TI revisado.
- El fantoma tiene la sangre quieta, salvo en `pyboost/flow.py`.

## Cómo explicar

Responde en español, con palabras simples y analogías cuando ayuden.
