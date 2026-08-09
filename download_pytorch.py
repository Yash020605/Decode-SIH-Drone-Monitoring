import os
import requests
import time
import sys

url = "https://download-r2.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp311-cp311-win_amd64.whl"
filename = "torch-2.5.1+cu121-cp311-cp311-win_amd64.whl"

def download_with_resume(url, filename):
    headers = {}
    if os.path.exists(filename):
        downloaded = os.path.getsize(filename)
        headers["Range"] = f"bytes={downloaded}-"
    else:
        downloaded = 0

    response = requests.head(url, timeout=10)
    total_size = int(response.headers.get("content-length", 0))
    if downloaded > 0:
        total_size += downloaded
    
    if downloaded == total_size and total_size > 0:
        print(f"Already fully downloaded: {filename}")
        return True

    print(f"Resuming download from {downloaded / (1024*1024):.2f} MB. Total size: {total_size / (1024*1024):.2f} MB")
    
    with requests.get(url, headers=headers, stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(filename, "ab") as f:
            start_time = time.time()
            for chunk in r.iter_content(chunk_size=1024*1024): # 1MB chunks
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    elapsed = time.time() - start_time
                    if elapsed > 10: # Print every 10 seconds
                        print(f"Downloaded {downloaded / (1024 * 1024):.2f} MB / {total_size / (1024 * 1024):.2f} MB ({downloaded/total_size*100:.1f}%)")
                        sys.stdout.flush()
                        start_time = time.time()
    return True

if __name__ == "__main__":
    while True:
        try:
            success = download_with_resume(url, filename)
            if success:
                print("Download complete!")
                break
        except Exception as e:
            print(f"Download interrupted: {e}. Retrying in 5 seconds...")
            time.sleep(5)
