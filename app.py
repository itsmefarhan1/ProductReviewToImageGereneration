import os, io, argparse, textwrap
from datetime import datetime
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PIL import Image as PILImage
import pandas as pd

# ---------- config ----------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = os.getenv("MODEL_ID", "black-forest-labs/FLUX.1-schnell")
DEFAULT_CSV = "reviews.csv"          # change if your file is elsewhere (e.g., "data/reviews.csv")
OUT_DIR = "out"

if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN is missing. Put it in a .env file: HF_TOKEN=hf_xxx")

# force provider so routing is stable on serverless
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN, provider="hf-inference")

NEGATIVE = "blurry, watermark, text, extra straps, duplicate handles, distorted, lowres, artifacts"

# ---------- prompt engineering ----------
def build_prompt(review: str) -> tuple[str, str]:
    """Deterministic, clean ecommerce product-photo prompt."""
    positive = (
        f"Ecommerce product photo of a leather handbag: {review}, "
        "clean seamless white background, soft studio lighting, detailed leather grain, photorealistic"
    )
    return positive, NEGATIVE

# ---------- generation ----------
def gen_image(review_text: str, width=768, height=768) -> PILImage.Image:
    pos, neg = build_prompt(review_text)
    res = client.text_to_image(prompt=pos, negative_prompt=neg, width=width, height=height)
    return res if isinstance(res, PILImage.Image) else PILImage.open(io.BytesIO(res))

def save_image(img: PILImage.Image, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.png")
    img.save(path)
    return path

# ---------- CSV helpers ----------
def load_reviews(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"id", "review"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} must have columns: id, review")
    return df

def list_ids(df: pd.DataFrame, width=90, max_rows=None):
    rows = df if max_rows is None else df.head(max_rows)
    print("\nAvailable reviews (id | preview):\n")
    for rid, review in rows[["id", "review"]].itertuples(index=False):
        preview = textwrap.shorten(str(review), width=width, placeholder="…")
        print(f"- {rid:>4} | {preview}")
    print()

# ---------- run modes ----------
def generate_by_id(csv_path: str, review_id: str, out_dir: str, width=768, height=768):
    df = load_reviews(csv_path)
    row = df.loc[df["id"].astype(str) == str(review_id)]
    if row.empty:
        list_ids(df, max_rows=30)
        raise SystemExit(f"ID not found in {csv_path}: {review_id}")
    review_text = row.iloc[0]["review"]
    img = gen_image(review_text, width=width, height=height)
    path = save_image(img, out_dir, str(review_id))
    # log manifest line
    manifest_line = (
        f'{review_id},"{review_text.replace('"','""')}",{MODEL_ID},{width},{height},{path},'
        f'{datetime.utcnow().isoformat()}'
    )
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "results.csv")
    header = "id,review,model,width,height,image_path,timestamp_utc"
    if not os.path.exists(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(manifest_line + "\n")
    print("Saved:", path)
    print("Logged to:", manifest_path)

def pick_interactive(csv_path: str, out_dir: str, width=768, height=768):
    df = load_reviews(csv_path)
    list_ids(df)
    choice = input("Type an ID to generate: ").strip()
    generate_by_id(csv_path, choice, out_dir, width=width, height=height)

# ---------- CLI ----------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate handbag image from reviews.csv by ID.")
    p.add_argument("--csv", type=str, default=DEFAULT_CSV, help="Path to CSV with columns: id,review")
    p.add_argument("--id", type=str, help="Review ID to generate (e.g., R007)")
    p.add_argument("--list", action="store_true", help="List available IDs and previews")
    p.add_argument("--pick", action="store_true", help="Interactive pick by ID")
    p.add_argument("--out", type=str, default=OUT_DIR, help="Output directory")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=768)
    args = p.parse_args()

    if args.list:
        list_ids(load_reviews(args.csv))
    elif args.pick:
        pick_interactive(args.csv, args.out, width=args.width, height=args.height)
    elif args.id:
        generate_by_id(args.csv, args.id, args.out, width=args.width, height=args.height)
    else:
        p.print_help()