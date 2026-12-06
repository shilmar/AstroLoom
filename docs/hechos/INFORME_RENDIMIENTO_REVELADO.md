# Informe Técnico de Rendimiento, Concurrencia y Memoria — Módulo de Revelado (AstroLoom)

**Fecha de auditoría:** 2026-12-02 (limpiado el 2026-12-04)  
**Alcance pendiente:** `gui/developer/*`, `core/*` asociados al Revelado.  
**Nota:** Los bloques ya implementados y verificados (**1A, 1B, 1C, 1D núcleo, 2A, 2B, 2C, 3 y 4A [4.1, 4.3, 4.4, 4.5 parcial]**) se han trasladado a `docs/hechos/INFORME_TAREAS_TERMINADAS.md`.

---

## 0. Decisiones de diseño aplicables a los pendientes

1. **Gestión de RAM del historial (`undo_stack`):** Se aprueba mantener una cola acotada en memoria (**5–10 pasos recientes**) y **volcar a disco** los pasos pesados más antiguos (o bloques cada 5 pasos) en imágenes de alta resolución.
2. **Desbloqueo del hilo UI Qt:** Cualquier acción restante full-res debe ejecutarse en `CallableTaskWorker(QThread)` con progreso, cancelación y guardas anti-reentrada.

---

## 1. Tareas Pendientes

### 1.1. Bloque 1 — Subtarea 1D (Restante: Desbloqueo del hilo UI Qt)

| Subtarea | Objetivo concreto | Archivos principales | Estado |
|---|---|---|---|
| **1D (Restante)** | Desacoplar a `CallableTaskWorker(QThread)` con progreso y cancelación las operaciones bloqueantes restantes: `load_project`, `start_astro_reveal` y `_apply_crop` (Lanczos4 multi-array). *(`on_auto_stretch_starless_requested` omitido por petición del usuario).* | `gui/developer/io_project_manager.py`, `gui/developer/ai_workers_controller.py`, `gui/developer/canvas_tools.py` | **Pendiente (requiere decisión UI/contrato)** |

### 1.2. Bloque 4 — Reducción de RAM restante (4.2 y 4.5)

| Subtarea | Objetivo concreto | Archivos principales | Estado |
|---|---|---|---|
| **4.2 (`undo_stack` híbrido RAM + Disco)** | Mantener **5–10 snapshots pesados recientes en RAM** y serializar/descargar a almacenamiento temporal los pasos anteriores para evitar crecimientos de 4–10+ GB en sesiones largas a 24–60 MP. | `gui/developer/history_presets.py` | **Pendiente** |
| **4.5 (Optimizaciones selectivas 2D / copias)** | Evitar expandir máscaras `(H, W)` a `(H, W, 3)` (`+183 MB` por copia a 24 MP) en el pipeline donde aún aplique y suprimir caches espejo redundantes restantes en `render_engine.py`. | `gui/developer/pipeline_stages.py`, `gui/developer/render_engine.py`, `core/mask_layers.py` | **Pendiente** |
