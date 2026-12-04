"""Reanálisis documental recuperado el 2026-12-04; no es el script histórico.
No usa audio ni hardware. Corrige solo el fallo de normalización documentado
para la frase «me equivoqué», conservando las clasificaciones originales.
"""
import csv
import unicodedata
from pathlib import Path

base = Path(__file__).resolve().parent

def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text.casefold())
                   if unicodedata.category(c) != 'Mn').strip()

with (base / 'resultados_vosk.csv').open(encoding='utf-8', newline='') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fields = reader.fieldnames
assert len(rows) == 40
for r in rows:
    action = r['accion_detectada']
    if action == 'DESCONOCIDO' and norm(r['transcripcion_en_vivo']) == 'me equivoque':
        action = 'CANCELAR'
    r['accion_detectada_corregida'] = action
    r['accion_correcta_corregida'] = int(action == r['accion_esperada'])
with (base / 'resultados_vosk_corregidos.csv').open('w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields + ['accion_detectada_corregida', 'accion_correcta_corregida'])
    w.writeheader()
    w.writerows(rows)
with (base / 'resumen_vosk_corregido.csv').open('w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['distancia_m','n','frases_exactas','frases_exactas_pct','acciones_correctas_originales','acciones_correctas_originales_pct','acciones_correctas_corregidas','acciones_correctas_corregidas_pct'])
    for d in ['0.5','1','3','5','TOTAL']:
        sub = rows if d == 'TOTAL' else [r for r in rows if r['distancia_m'] == d]
        n = len(sub)
        e = sum(int(r['frase_exacta_correcta']) for r in sub)
        a = sum(int(r['accion_correcta']) for r in sub)
        c = sum(int(r['accion_correcta_corregida']) for r in sub)
        w.writerow([d,n,e,f'{100*e/n:.2f}',a,f'{100*a/n:.2f}',c,f'{100*c/n:.2f}'])
assert sum(int(r['frase_exacta_correcta']) for r in rows) == 34
assert sum(int(r['accion_correcta']) for r in rows) == 32
assert sum(int(r['accion_correcta_corregida']) for r in rows) == 35
for cat in ['EMERGENCIA','CANCELAR']:
    sub = [r for r in rows if r['accion_esperada'] == cat]
    print(cat, sum(int(r['accion_correcta_corregida']) for r in sub), '/', len(sub))
print('Exacta: 34/40; funcional original: 32/40; funcional corregida: 35/40')
