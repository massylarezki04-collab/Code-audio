import os
import sys
import subprocess
import tempfile
from pathlib import Path
import pandas as pd
from faster_whisper import WhisperModel

# --- CONFIGURATION ---
# On force le dossier de stockage pour éviter les erreurs de droits Windows
MODEL_PATH = r"C:\Users\Invite Labo\Documents\Massyl\whisper_models"
os.makedirs(MODEL_PATH, exist_ok=True)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

LANGUAGE = "en"
SAMPLE_RATE = 16000
MODEL_NAME = "tiny"  # On commence par tiny pour valider que ça marche
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

def ffmpeg_to_wav16k_mono(in_path, out_path):
    cmd = ["ffmpeg", "-y", "-i", str(in_path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(out_path)]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)

def main():
    print("=== Script démarré ===")
    
    # On définit le fichier manuellement pour être sûr (vu que le .wmv est là)
    in_file = r"C:\Users\Invite Labo\Downloads\Biopac_sub_305_task_vn_run_0001.wmv"
    in_path = Path(in_file)
    
    if not in_path.exists():
        print(f"ERREUR : Le fichier est introuvable ici : {in_path}")
        return

    out_xlsx = in_path.with_suffix("").as_posix() + "_words.xlsx"
    
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "input_16k_mono.wav"
        
        print("=== Conversion FFmpeg en cours ===")
        ffmpeg_to_wav16k_mono(in_path, wav_path)
        
        print(f"=== Chargement du modèle Whisper ({MODEL_NAME}) ===")
        # On télécharge le modèle dans le dossier spécifique
        model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE, download_root=MODEL_PATH)
        
        print("=== Transcription en cours (patience...) ===")
        segments, info = model.transcribe(str(wav_path), language=LANGUAGE, word_timestamps=True)

        rows = []
        for seg in segments:
            if seg.words:
                for w in seg.words:
                    rows.append({"word": w.word.strip(), "time_s": round(w.start, 3)})
            else:
                rows.append({"word": seg.text.strip(), "time_s": round(seg.start, 3)})

        if rows:
            df = pd.DataFrame(rows)
            df.to_excel(out_xlsx, index=False)
            print(f"✅ SUCCÈS ! Fichier créé : {out_xlsx}")
        else:
            print("❌ Aucun mot détecté.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ ERREUR CRITIQUE : {e}")
    input("\nAppuie sur Entrée pour fermer...")
