import os
from huggingface_hub import HfApi

def main():
    print("=== Hugging Face Model Uploader ===")
    token = input("1. Masukkan Hugging Face Access Token Anda (berawalan 'hf_'): ").strip()
    if not token:
        print("Token tidak boleh kosong!")
        return

    repo_id = input("2. Masukkan nama repository tujuan (contoh: username/mindcheck-model): ").strip()
    if not repo_id:
        print("Nama repository tidak boleh kosong!")
        return

    api = HfApi()

    print(f"\nMemeriksa/membuat repository '{repo_id}'...")
    try:
        api.create_repo(repo_id=repo_id, token=token, exist_ok=True)
    except Exception as e:
        print(f"Gagal membuat/mengakses repository: {e}")
        return

    print("Mengunggah model.pt ke Hugging Face...")
    try:
        api.upload_file(
            path_or_fileobj="/Users/rezaal/Documents/coding/NLP_AOL/NOTEBOOK&MODEL/model.pt",
            path_in_repo="model.pt",
            repo_id=repo_id,
            token=token,
        )
        print("\n✅ Upload berhasil! Model Anda sekarang ada di Hugging Face.")
        print(f"🔗 Link: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"❌ Gagal mengunggah model: {e}")

if __name__ == "__main__":
    main()
