import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from backbone.feature_extract import HybridResNetBackbone
from Model.FuzzyModel import FuzzyModel, ScoreCombinerNet as _ScoreCombinerNet
from backbone.loss import StructureAwareClipLoss
from utils.samplers import ClassSpecificBatchSampler

# --- SCORE COMBINER NEURAL NETWORK (match main.py) ---
class ScoreCombinerNet(_ScoreCombinerNet):
    def __init__(self, hidden_dim=64):
        super().__init__(hidden_dim=hidden_dim, dropout=0.2, temperature=1.0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test_single_pair(path_img1, path_img2, backbone_weight_path, relation_weight_path, score_combiner_weight_path=None):
    # One owner for all three feature branches and the fuzzy scorer.
    fuzzy = FuzzyModel.from_checkpoints(
        backbone_weight_path, relation_weight_path, score_combiner_weight_path,
        device=device, profile="pair_test", use_combiner=True)

    # 3. Preprocess ảnh
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img1 = transform(Image.open(path_img1).convert('RGB')).unsqueeze(0).to(device)
    img2 = transform(Image.open(path_img2).convert('RGB')).unsqueeze(0).to(device)

    # 4. Chạy Inference (3-branch architecture)
    with torch.no_grad():
        score = fuzzy(img1, img2)

    print(f"--- KẾT QUẢ TEST ---")
    img1_path = r"E:\DATASET-FSCIL\CUB_200_2011 - Copy\images\001.Black_footed_Albatross\Black_Footed_Albatross_0074_59.jpg"
    img2_path = r"E:\DATASET-FSCIL\CUB_200_2011 - Copy\images\003.Sooty_Albatross\Sooty_Albatross_0013_796402.jpg"
    print(f"Ảnh 1: {img1_path}")
    print(f"Ảnh 2: {img2_path}")
    print(f"🔥 Score tương đồng: {score.item():.4f}")
    
    if score.item() > 0.86:
        print("✅ Kết luận: Cùng loài (Predict: SAME)")
    else:
        print("❌ Kết luận: Khác loài (Predict: DIFFERENT)")
path_img1=r"E:\DATASET-FSCIL\CUB_200_2011\images\001.Black_footed_Albatross\Black_Footed_Albatross_0074_59.jpg"
path_img2=r"E:\DATASET-FSCIL\CUB_200_2011\images\001.Black_footed_Albatross\Black_Footed_Albatross_0076_417.jpg"
# --- CHẠY THỬ ---
print(f"Ảnh 1: {path_img1}") # Dùng path_img1 thay vì hard-code string
print(f"Ảnh 2: {path_img2}")
test_single_pair(
    path_img1=r"E:\DATASET-FSCIL\CUB_200_2011\building model\train\001.Black_footed_Albatross\Black_Footed_Albatross_0010_796097.jpg",
    path_img2=r"E:\DATASET-FSCIL\CUB_200_2011\building model\train\200.Common_Yellowthroat\Common_Yellowthroat_0003_190521.jpg", # Chim sẻ
    backbone_weight_path="weights/backbone_full.pth",
    relation_weight_path="weights/relation_full.pth",
    score_combiner_weight_path="weights/score_combiner_full.pth"
)
