import math
import numpy as np
from scipy.ndimage import uniform_filter


def calculate_ec(img, bits_message: int):
    height, width = img.size
    total_pixels = height * width
    return bits_message / total_pixels


def calculate_mse_rmse_psnr(pixels: list, stegopixels: list):
    mse = np.mean((pixels - stegopixels) ** 2)
    rmse = math.sqrt(mse)
    if mse == 0:
        return 0, 0, 0.0
    psnr = 10 * math.log10((255.0**2) / mse)

    return mse, rmse, psnr


def calculate_ssim(pixels: list, stegopixels: list, option: str, window_size=11):
    if option == '1':
        colour = 0
    elif option == '2':
        colour = 1
    elif option == '3':
        colour = 2

    img = pixels[:, :, colour].astype(np.float64)
    stegoimg = stegopixels[:, :, colour].astype(np.float64)

    K1 = 0.01
    K2 = 0.03
    L = 255
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    average_img = uniform_filter(img, size=window_size)
    average_stego = uniform_filter(stegoimg, size=window_size)

    disp_img = uniform_filter(img ** 2, size=window_size) - average_img**2
    disp_stego = uniform_filter(stegoimg ** 2, size=window_size) - average_stego**2
    disp_image_stego = uniform_filter(img*stegoimg, size=window_size) - average_stego*average_img

    numerator = (2 * average_img * average_stego + C1) * (2 * disp_image_stego + C2)
    denominator = (average_img**2 + average_stego**2 + C1) * (disp_img + disp_stego + C2)
    
    ssim_map = numerator / denominator
    return np.mean(ssim_map)


def calculate_ber(message_bits: str, extracted_bits: str):
    errors = sum(o != e for o, e in zip(message_bits, extracted_bits))
    return errors / len(message_bits)


def calculate_ncc(message_bits: str, extracted_bits: str):
    message = np.array([float(bit) for bit in message_bits], dtype=np.float64)
    extracted = np.array([float(bit) for bit in extracted_bits], dtype=np.float64)

    numerator = np.sum(message * extracted)
    denominator = np.sqrt(np.sum(message ** 2)) * np.sqrt(np.sum(extracted ** 2))

    if denominator == 0:
        return 0.0

    return numerator / denominator




    