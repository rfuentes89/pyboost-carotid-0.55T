---
name: verify
description: Comprueba cambios en pyboost (secuencias BOOST/MRA a 0.55T, preparación, lectura, fantoma u optimización). Úsala antes de dar por terminado cualquier cambio en pyboost/, scripts/ o seq/.
---

# Verificar un cambio en pyboost

Ejecuta desde la raíz del repositorio, con el entorno virtual activado
(`pip install -r requirements.txt`).

## 1. Tests

```bash
python -m pytest tests/ -q
```

## 2. Secuencias

```bash
python .claude/skills/verify/check_seq.py
```

Si dice `DISTINTA`, decide si el cambio de la secuencia era intencional:

- No lo era: es un error. Busca la causa.
- Sí lo era: explica qué cambió (TE, TR, ángulos, duración) y pregunta antes de
  regenerar los archivos de `seq/`.

Compara el B1+rms con el de antes del cambio e informa si subió.

## 3. Contraste (si cambió la física: preparación, lectura, parámetros o fantoma)

```bash
python scripts/image_mra_phantom.py --out /tmp/mra_phantom.png
```

Muestra la imagen y los números antes y después del cambio. Para BOOST usa
`scripts/image_carotid_phantom.py`.

## 4. Informe

Termina siempre con dos listas: **comprobado** y **no comprobado**.

No comprobado por estos pasos:

- **SAR en W/kg.** Los scripts `write_*` solo informan B1+rms y B1 máximo, que
  dependen de los pulsos y no del paciente. Nunca escribas que el SAR está bien.
- **PNS** y límites combinados de gradiente. `check_timing` no los cubre.
- **Flujo sanguíneo real** y comportamiento en el escáner.

No se puede llevar una secuencia al escáner solo porque estos pasos pasen.
