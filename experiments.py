from PIL import Image, ImageFilter
import numpy as np
import random
import math
from efficiency import *
from pvd import *
import os
import matplotlib.pyplot as pyplot


def calculate_maximum_info(image: str, option: str):
    img = Image.open(image).convert('RGB')
    pixels = np.array(img)

    height, width, _ = pixels.shape
    if option == '1':
        colour = 0
    elif option == '2':
        colour = 1
    elif option == '3':
        colour = 2

    max_info = 0
    for string in range(height):
        for pixel in range(0, width - 1, 2):

            first_pixel = int(pixels[string][pixel][colour])
            second_pixel = int(pixels[string][pixel + 1][colour])

            difference = abs(first_pixel - second_pixel)
            for n in range(3, 8):
                if difference > 2**n:
                    n += 1
                elif difference < 2**n:
                    if n == 3:
                        interval = (0, 7)
                    else:
                        interval = (2**(n-1), 2**n)
                    break
                elif difference == 2**n:
                    interval = (2**n, 2**(n+1))
                    break

            bits_available = int(math.log((interval[1] - interval[0] + 1), 2))   
            max_info += bits_available

    message = ''.join(str(random.randint(0, 1)) for _ in range(max_info))
    return message


def test_robustness(image, message, option):

    distortions = {
        'original': lambda img: img.copy(),
        'jpeg_90': lambda img: (img.save('jpeg90.jpg', quality=90), Image.open('jpeg90.jpg'))[1],
        'jpeg_70': lambda img: (img.save('jpeg70.jpg', quality=70), Image.open('jpeg70.jpg'))[1],
        'blur': lambda img: img.filter(ImageFilter.GaussianBlur(1)),
        'noise': lambda img: add_noise(img)
    }

    results = []
    original_img = Image.open(image)

    for name, distort in distortions.items():
        if name != 'original':
            processed_img = distort(original_img.copy())
            
            processed_path = f'{name}_{image}'
            processed_img.save(processed_path, format='PNG')
        else:
            processed_path = image
        
        extracted = extraction(processed_path, option, len(message))
        
        ber = calculate_ber(message, extracted)
        ncc = calculate_ncc(message, extracted)
        
        results.append({
            'distortion': name,
            'ber': ber,
            'ncc': ncc,
        })
    
    for res in results:
        print(f"{res['distortion']}: BER = {res['ber']:.4f}, NCC = {res['ncc']:.4f}")


def add_noise(img):
    arr = np.array(img)
    noise = np.random.randint(-20, 20, arr.shape, dtype=np.int16)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def build_histogram(image, stegoimage, option):
    img = Image.open(image).convert('RGB')
    stegoimg = Image.open(stegoimage).convert('RGB')
    
    if option == '1':
        colour = 0
    elif option == '2':
        colour = 1
    elif option == '3':
        colour = 2

    pixels = np.array(img)[:, :, colour].flatten()
    stegopixels = np.array(stegoimg)[:, :, colour].flatten()

    pyplot.figure(figsize=(12, 6))

    pyplot.subplot(1, 2, 1)
    pyplot.hist(pixels, bins=256, range=(0, 256), color='red', alpha=0.7)
    pyplot.title(f'Оригинальное изображение')
    pyplot.xlabel('Значение пикселя')
    pyplot.ylabel('Частота')
    
    # Гистограмма стегоизображения
    pyplot.subplot(1, 2, 2)
    pyplot.hist(stegopixels, bins=256, range=(0, 256), color='blue', alpha=0.7)
    pyplot.title(f'Стегоизображение')
    pyplot.xlabel('Значение пикселя')
    pyplot.ylabel('Частота')
    
    pyplot.tight_layout()
    pyplot.show()