import cv2
from skimage.metrics import structural_similarity as ssim

def ssim_sim(img1, img2):
    im1 = cv2.imread(img1, cv2.IMREAD_GRAYSCALE)
    im2 = cv2.imread(img2, cv2.IMREAD_GRAYSCALE)
    h, w = im1.shape
    im2r = cv2.resize(im2, (w, h), interpolation=cv2.INTER_AREA)
    score, _ = ssim(im1, im2r, full=True)
    return score

def which_more_similar_ssim(query, cand1, cand2):
    s1 = ssim_sim(query, cand1)
    s2 = ssim_sim(query, cand2)
    
which_more_similar_ssim('test.jpeg', 'test1.jpeg', 'test3.jpeg')