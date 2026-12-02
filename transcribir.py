"""
Traductor Voz - transcriptor de notas de voz con faster-whisper (GPU NVIDIA con respaldo en CPU).

Abre una ventana donde eliges la carpeta, seleccionas uno o varios audios y los transcribes.
Cada transcripción se guarda junto al audio como <nombre>.txt.

Uso:
    python transcribir.py                  -> abre la ventana en la última carpeta usada
    python transcribir.py C:\\ruta\\carpeta  -> abre la ventana en esa carpeta
    python transcribir.py audio.ogg        -> abre la ventana con ese audio ya seleccionado

Teclado:
    Tab / Shift+Tab   moverse entre controles
    Flechas           moverse en la lista de audios (Shift/Ctrl para seleccionar varios)
    Enter o doble clic en la lista, o Ctrl+Enter en cualquier parte -> transcribir
    Ctrl+O            elegir carpeta
    F5                refrescar la lista

Requisitos:
    pip install faster-whisper nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
"""

import os
import sys
import json
import time
import queue
import threading
import subprocess
import importlib.util
from pathlib import Path
from datetime import datetime

# --- En el .exe sin consola no hay stdout/stderr; las barras de descarga fallarían sin esto ---
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


# --- Registrar las DLL de CUDA (antes de importar faster_whisper) ---
def _dirs_cuda() -> list[str]:
    dirs = []
    if getattr(sys, "frozen", False):
        # Dentro del .exe de PyInstaller las DLL van en _internal\nvidia\<lib>\bin
        base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        dirs = [os.path.join(base, "nvidia", lib, "bin") for lib in ("cublas", "cudnn")]
    else:
        # Ejecutando con Python: las DLL vienen de los paquetes pip nvidia-*-cu12
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            try:
                spec = importlib.util.find_spec(pkg)
            except ModuleNotFoundError:
                spec = None
            if spec and spec.submodule_search_locations:
                dirs.append(os.path.join(list(spec.submodule_search_locations)[0], "bin"))
    return [d for d in dirs if os.path.isdir(d)]


for _bin in _dirs_cuda():
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_bin)
    os.environ["PATH"] = _bin + os.pathsep + os.environ["PATH"]

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import av
import numpy as np
from faster_whisper import WhisperModel

# --- Configuración ---
EXTENSIONES = (".ogg", ".opus", ".mp3", ".m4a", ".wav", ".aac", ".flac", ".mp4", ".webm", ".wma")
MODELOS = ("large-v3", "large-v3-turbo", "medium", "small")
DISPOSITIVOS = ("Auto", "GPU", "CPU")
IDIOMA = "es"
CONFIG = Path.home() / ".traductor_voz.json"


# ----------------------------------------------------------------------------- utilidades

def cargar_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def guardar_config(datos: dict) -> None:
    try:
        CONFIG.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def cargar_audio(ruta: Path) -> np.ndarray:
    """Decodifica cualquier audio (ogg/opus de WhatsApp, mp3, m4a, wav...) a 16 kHz mono float32."""
    partes = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(str(ruta)) as cont:
        if not cont.streams.audio:
            raise ValueError("el archivo no contiene audio")
        for frame in cont.decode(audio=0):
            for f in resampler.resample(frame):
                partes.append(f.to_ndarray().flatten())
        for f in resampler.resample(None) or []:
            partes.append(f.to_ndarray().flatten())
    if not partes:
        raise ValueError("no se pudo leer audio del archivo")
    return np.concatenate(partes).astype(np.float32) / 32768.0


def abrir_en_explorador(ruta: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(ruta)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(ruta)])
    else:
        subprocess.Popen(["xdg-open", str(ruta)])


# ----------------------------------------------------------------------------- ventana

class App:
    def __init__(self, root: tk.Tk, inicial: Path | None):
        self.root = root
        self.cola: queue.Queue = queue.Queue()
        self.modelo_cargado: tuple[str, str] | None = None
        self.modelo_obj: WhisperModel | None = None
        self.gpu_fallo = False
        self.ocupado = False
        self.archivos: list[Path] = []

        cfg = cargar_config()
        carpeta = cfg.get("carpeta") or os.getcwd()
        preseleccion = None
        if inicial:
            if inicial.is_dir():
                carpeta = str(inicial)
            elif inicial.is_file():
                carpeta, preseleccion = str(inicial.parent), inicial.name

        self.carpeta = tk.StringVar(value=carpeta)
        self.modelo = tk.StringVar(value=cfg.get("modelo", "large-v3"))
        self.dispositivo = tk.StringVar(value=cfg.get("dispositivo", "Auto"))
        self.contexto = tk.StringVar(value=cfg.get("contexto", ""))
        self.estado = tk.StringVar(value="Selecciona uno o más audios y presiona Transcribir.")

        self._construir()
        self.refrescar_lista(seleccionar=[preseleccion] if preseleccion else None)
        self.root.after(100, self._procesar_cola)

    # ------------------------------------------------------------------ interfaz
    def _construir(self) -> None:
        r = self.root
        r.title("Traductor Voz - Transcriptor")
        r.geometry("900x680")
        r.minsize(700, 520)
        r.columnconfigure(0, weight=1)
        r.rowconfigure(1, weight=1)
        r.rowconfigure(4, weight=2)

        # Carpeta
        fc = ttk.Frame(r, padding=(10, 10, 10, 4))
        fc.grid(row=0, column=0, sticky="ew")
        fc.columnconfigure(1, weight=1)
        ttk.Label(fc, text="Carpeta:").grid(row=0, column=0, padx=(0, 6))
        ent = ttk.Entry(fc, textvariable=self.carpeta)
        ent.grid(row=0, column=1, sticky="ew")
        ent.bind("<Return>", lambda e: self.refrescar_lista())
        ttk.Button(fc, text="Examinar carpeta…", command=self.elegir_carpeta).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(fc, text="Abrir archivo(s)…", command=self.elegir_archivos).grid(row=0, column=3, padx=(6, 0))

        # Lista de audios
        fl = ttk.LabelFrame(r, text="Audios (más recientes primero · ✓ = ya transcrito)", padding=6)
        fl.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)
        fl.columnconfigure(0, weight=1)
        fl.rowconfigure(0, weight=1)
        self.lista = tk.Listbox(fl, selectmode=tk.EXTENDED, activestyle="dotbox",
                                font=("Consolas", 10), exportselection=False)
        self.lista.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(fl, orient="vertical", command=self.lista.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.lista.configure(yscrollcommand=sb.set)
        self.lista.bind("<Double-Button-1>", lambda e: self.iniciar())
        self.lista.bind("<Return>", lambda e: self.iniciar())

        # Opciones
        fo = ttk.Frame(r, padding=(10, 4))
        fo.grid(row=2, column=0, sticky="ew")
        fo.columnconfigure(5, weight=1)
        ttk.Label(fo, text="Modelo:").grid(row=0, column=0, padx=(0, 4))
        ttk.Combobox(fo, textvariable=self.modelo, values=MODELOS, state="readonly", width=15).grid(row=0, column=1)
        ttk.Label(fo, text="Dispositivo:").grid(row=0, column=2, padx=(12, 4))
        ttk.Combobox(fo, textvariable=self.dispositivo, values=DISPOSITIVOS, state="readonly", width=7).grid(row=0, column=3)
        ttk.Label(fo, text="Contexto:").grid(row=0, column=4, padx=(12, 4))
        ttk.Entry(fo, textvariable=self.contexto).grid(row=0, column=5, sticky="ew")
        self.btn = ttk.Button(fo, text="Transcribir  (Ctrl+Enter)", command=self.iniciar)
        self.btn.grid(row=0, column=6, padx=(12, 0))

        # Progreso
        fp = ttk.Frame(r, padding=(10, 2))
        fp.grid(row=3, column=0, sticky="ew")
        fp.columnconfigure(0, weight=1)
        self.pb = ttk.Progressbar(fp, mode="determinate", maximum=100)
        self.pb.grid(row=0, column=0, sticky="ew")
        ttk.Label(fp, textvariable=self.estado).grid(row=1, column=0, sticky="w", pady=(2, 0))

        # Resultado
        ft = ttk.LabelFrame(r, text="Transcripción (editable)", padding=6)
        ft.grid(row=4, column=0, sticky="nsew", padx=10, pady=4)
        ft.columnconfigure(0, weight=1)
        ft.rowconfigure(0, weight=1)
        self.texto = tk.Text(ft, wrap="word", font=("Segoe UI", 10), undo=True)
        self.texto.grid(row=0, column=0, sticky="nsew")
        sbt = ttk.Scrollbar(ft, orient="vertical", command=self.texto.yview)
        sbt.grid(row=0, column=1, sticky="ns")
        self.texto.configure(yscrollcommand=sbt.set)
        # Tab dentro del texto salta al siguiente control en vez de insertar un tabulador
        self.texto.bind("<Tab>", lambda e: (e.widget.tk_focusNext().focus_set(), "break")[1])
        self.texto.bind("<Shift-Tab>", lambda e: (e.widget.tk_focusPrev().focus_set(), "break")[1])
        self.texto.mark_set("inicio_archivo", "1.0")
        self.texto.mark_gravity("inicio_archivo", "left")

        # Acciones
        fa = ttk.Frame(r, padding=(10, 4, 10, 10))
        fa.grid(row=5, column=0, sticky="ew")
        ttk.Button(fa, text="Copiar", command=self.copiar).pack(side="left")
        ttk.Button(fa, text="Guardar como…", command=self.guardar_como).pack(side="left", padx=6)
        ttk.Button(fa, text="Abrir carpeta", command=lambda: abrir_en_explorador(Path(self.carpeta.get()))).pack(side="left")
        ttk.Button(fa, text="Limpiar", command=lambda: self.texto.delete("1.0", "end")).pack(side="left", padx=6)

        # Atajos globales
        r.bind("<Control-Return>", lambda e: self.iniciar())
        r.bind("<Control-o>", lambda e: self.elegir_carpeta())
        r.bind("<F5>", lambda e: self.refrescar_lista())

    # ------------------------------------------------------------------ lista de archivos
    def refrescar_lista(self, seleccionar: list[str] | None = None) -> None:
        carpeta = Path(self.carpeta.get())
        if seleccionar is None:
            seleccionar = [self.archivos[i].name for i in self.lista.curselection()]
        self.lista.delete(0, "end")
        self.archivos = []
        if not carpeta.is_dir():
            self.estado.set(f"La carpeta no existe: {carpeta}")
            return
        archivos = [p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES]
        archivos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in archivos:
            st = p.stat()
            hecho = "✓" if p.with_suffix(".txt").exists() else " "
            fecha = datetime.fromtimestamp(st.st_mtime).strftime("%d-%m-%Y %H:%M")
            tam = f"{st.st_size / 1024:,.0f} KB"
            self.lista.insert("end", f" {hecho}  {fecha}  {tam:>10}   {p.name}")
            self.archivos.append(p)

        if not archivos:
            self.estado.set("No hay audios en esta carpeta. Usa «Examinar carpeta…» o «Abrir archivo(s)…».")
            return
        marcados = [i for i, p in enumerate(self.archivos) if p.name in (seleccionar or [])]
        for i in marcados or [0]:
            self.lista.selection_set(i)
        self.lista.activate((marcados or [0])[0])
        self.lista.see((marcados or [0])[0])
        self.lista.focus_set()
        if not self.ocupado:
            self.estado.set(f"{len(archivos)} audio(s) en la carpeta. Selecciona y presiona Enter para transcribir.")

    def elegir_carpeta(self) -> None:
        d = filedialog.askdirectory(initialdir=self.carpeta.get(), title="Elige la carpeta con los audios")
        if d:
            self.carpeta.set(d)
            self.refrescar_lista(seleccionar=[])

    def elegir_archivos(self) -> None:
        rutas = filedialog.askopenfilenames(
            initialdir=self.carpeta.get(),
            title="Elige uno o más audios",
            filetypes=[("Audio", " ".join(f"*{e}" for e in EXTENSIONES)), ("Todos", "*.*")],
        )
        if rutas:
            self.carpeta.set(str(Path(rutas[0]).parent))
            self.refrescar_lista(seleccionar=[Path(x).name for x in rutas])

    # ------------------------------------------------------------------ transcripción
    def iniciar(self) -> None:
        if self.ocupado:
            return
        sel = self.lista.curselection()
        if not sel:
            messagebox.showinfo("Traductor Voz", "Selecciona al menos un audio de la lista.")
            return
        rutas = [self.archivos[i] for i in sel]
        guardar_config({
            "carpeta": self.carpeta.get(),
            "modelo": self.modelo.get(),
            "dispositivo": self.dispositivo.get(),
            "contexto": self.contexto.get(),
        })
        self.ocupado = True
        self.btn.state(["disabled"])
        self.texto.delete("1.0", "end")
        self.pb.configure(value=0)
        threading.Thread(
            target=self._trabajo,
            args=(rutas, self.modelo.get(), self.dispositivo.get(), self.contexto.get().strip()),
            daemon=True,
        ).start()

    def _post(self, tipo: str, dato=None) -> None:
        self.cola.put((tipo, dato))

    def _obtener_modelo(self, nombre: str, device: str) -> WhisperModel:
        clave = (nombre, device)
        if self.modelo_cargado != clave:
            self.modelo_obj = None  # libera el anterior (VRAM) antes de cargar otro
            self._post("cargando", f"Cargando {nombre} en {'GPU' if device == 'cuda' else 'CPU'}… "
                                   f"(la primera vez lo descarga, puede tardar varios minutos)")
            compute = "float16" if device == "cuda" else "int8"
            self.modelo_obj = WhisperModel(nombre, device=device, compute_type=compute)
            self.modelo_cargado = clave
        return self.modelo_obj  # type: ignore[return-value]

    def _transcribir_uno(self, audio, nombre, device, contexto, i, n) -> str:
        modelo = self._obtener_modelo(nombre, device)
        dur = max(len(audio) / 16000, 1)
        self._post("estado", f"[{i + 1}/{n}] Transcribiendo en {'GPU' if device == 'cuda' else 'CPU'}…")
        segs, _ = modelo.transcribe(audio, language=IDIOMA, beam_size=5, vad_filter=True,
                                    initial_prompt=contexto or None)
        lineas = []
        # Los segmentos se generan de forma perezosa: un fallo de CUDA aparece aquí
        for s in segs:
            t = s.text.strip()
            lineas.append(t)
            self._post("segmento", t)
            self._post("progreso", (i + min(s.end / dur, 1)) / n * 100)
        return "\n".join(lineas)

    def _trabajo(self, rutas: list[Path], nombre: str, disp: str, contexto: str) -> None:
        inicio = time.time()
        n = len(rutas)
        hechos = 0
        for i, ruta in enumerate(rutas):
            try:
                self._post("inicio_archivo", (ruta.name, n))
                self._post("estado", f"[{i + 1}/{n}] Leyendo {ruta.name}…")
                audio = cargar_audio(ruta)

                if disp == "CPU" or (disp == "Auto" and self.gpu_fallo):
                    dispositivos = ["cpu"]
                elif disp == "GPU":
                    dispositivos = ["cuda"]
                else:
                    dispositivos = ["cuda", "cpu"]

                texto = None
                for j, dev in enumerate(dispositivos):
                    try:
                        texto = self._transcribir_uno(audio, nombre, dev, contexto, i, n)
                        break
                    except Exception as e:
                        self.modelo_obj, self.modelo_cargado = None, None
                        if dev == "cuda":
                            self.gpu_fallo = True
                        if j == len(dispositivos) - 1:
                            raise
                        self._post("reintentar", f"GPU no disponible ({e}). Pasando a CPU…")

                salida = ruta.with_suffix(".txt")
                salida.write_text(texto or "", encoding="utf-8")
                hechos += 1
            except Exception as e:
                self._post("segmento", f"[Error con {ruta.name}: {e}]")
                self._post("error", f"{ruta.name}:\n{e}")
        self._post("listo", (hechos, n, time.time() - inicio))

    def _procesar_cola(self) -> None:
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == "estado":
                    self.estado.set(dato)
                elif tipo == "cargando":
                    self.estado.set(dato)
                    self.pb.configure(mode="indeterminate")
                    self.pb.start(12)
                elif tipo == "inicio_archivo":
                    nombre, n = dato
                    if n > 1:
                        if self.texto.get("1.0", "end-1c"):
                            self.texto.insert("end", "\n")
                        self.texto.insert("end", f"── {nombre} ──\n")
                    self.texto.mark_set("inicio_archivo", "end-1c")
                elif tipo == "segmento":
                    self.texto.insert("end", dato + "\n")
                    self.texto.see("end")
                elif tipo == "reintentar":
                    self.texto.delete("inicio_archivo", "end-1c")
                    self.estado.set(dato)
                elif tipo == "progreso":
                    if str(self.pb.cget("mode")) == "indeterminate":
                        self.pb.stop()
                        self.pb.configure(mode="determinate")
                    self.pb.configure(value=dato)
                elif tipo == "error":
                    messagebox.showerror("Traductor Voz", dato)
                elif tipo == "listo":
                    hechos, n, seg = dato
                    self.pb.stop()
                    self.pb.configure(mode="determinate", value=100 if hechos else 0)
                    self.ocupado = False
                    self.btn.state(["!disabled"])
                    self.refrescar_lista()
                    dev = "GPU" if self.modelo_cargado and self.modelo_cargado[1] == "cuda" else "CPU"
                    self.estado.set(f"Listo: {hechos}/{n} audio(s) en {seg:.0f} s ({dev}). "
                                    f"Cada .txt quedó junto a su audio.")
        except queue.Empty:
            pass
        self.root.after(100, self._procesar_cola)

    # ------------------------------------------------------------------ acciones
    def copiar(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.texto.get("1.0", "end-1c"))
        self.estado.set("Transcripción copiada al portapapeles.")

    def guardar_como(self) -> None:
        sel = self.lista.curselection()
        sugerido = self.archivos[sel[0]].with_suffix(".txt").name if sel else "transcripcion.txt"
        ruta = filedialog.asksaveasfilename(initialdir=self.carpeta.get(), initialfile=sugerido,
                                            defaultextension=".txt", filetypes=[("Texto", "*.txt")])
        if ruta:
            Path(ruta).write_text(self.texto.get("1.0", "end-1c"), encoding="utf-8")
            self.estado.set(f"Guardado en {ruta}")


def main() -> None:
    if sys.platform.startswith("win"):
        try:  # texto nítido en pantallas con escalado
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    inicial = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None
    root = tk.Tk()
    try:
        App(root, inicial)
    except Exception as e:  # sin consola, un error al arrancar sería invisible
        messagebox.showerror("Traductor Voz", f"No se pudo iniciar:\n{e}")
        raise
    root.mainloop()


if __name__ == "__main__":
    main()