from PIL import Image
import numpy as np
import math
from efficiency import *


def embedding(image: str, message: str, option: str):
    img = Image.open(image).convert('RGB')
    pixels = np.array(img)

    stegopixels = pixels.copy()

    len_stegopixels = len(stegopixels)
    len_stegopixels_length = len(stegopixels[0])

    if option == '1':
        colour = 0
    elif option == '2':
        colour = 1
    elif option == '3':
        colour = 2

    message_empty = False

    while not message_empty and message != '':
        for string in range(len_stegopixels):
            for pixel in range(0, len_stegopixels_length, 2):
                if message == '': 
                    message_empty = True
                    break

                first_pixel = int(stegopixels[string][pixel][colour])
                second_pixel = int(stegopixels[string][pixel + 1][colour])

                difference = first_pixel - second_pixel
                difference_abs = abs(difference)
                for n in range(3, 8):
                    if difference_abs > 2**n:
                        n += 1
                    elif difference_abs < 2**n:
                        if n == 3:
                            interval = (0, 7)
                        else:
                            interval = (2**(n-1), 2**n)
                        break
                    elif difference_abs == 2**n:
                        interval = (2**n, 2**(n+1))
                        break

                bits_available = int(math.log((interval[1] - interval[0] + 1), 2))
                if len(message) < bits_available and len(message) != 1:
                    bits = message
                elif len(message) < bits_available and len(message) == 1:
                    bits = '0' + message
                else:
                    bits = message[-bits_available:]
                
                bits_decimal = int(bits, 2)

                new_difference = interval[0] + bits_decimal
                if difference < 0:
                    new_difference = -new_difference
                
                d_difference = (new_difference - difference) / 2

                if difference % 2 == 1:
                    new_pixel1 = first_pixel + math.ceil(d_difference)
                    new_pixel2 = second_pixel - math.floor(d_difference)
                else:
                    new_pixel1 = first_pixel + math.floor(d_difference)
                    new_pixel2 = second_pixel - math.ceil(d_difference)

                stegopixels[string][pixel][colour] = np.uint8(np.clip(new_pixel1, 0, 255))
                stegopixels[string][pixel+1][colour] = np.uint8(np.clip(new_pixel2, 0, 255))

                message = message[:-bits_available]
            
            if message_empty:
                break
            
    mse, rmse, psnr = calculate_mse_rmse_psnr(pixels, stegopixels)
    ssim_value = calculate_ssim(pixels, stegopixels, option)
    ec = calculate_ec(pixels, bits_decimal)
    
    new_img = Image.fromarray(stegopixels)
    new_img.save('new_' + image)

    return new_img, mse, rmse, psnr, ssim_value, ec


def extraction(stegoimage: str, option: str, message_length: int) -> str:
    if option == '1':
        colour = 0
    elif option == '2':
        colour = 1
    elif option == '3':
        colour = 2

    stego = Image.open(stegoimage).convert('RGB')
    stegostegopixels = np.array(stego)

    len_stegopixels = len(stegostegopixels)
    len_stegopixels_length = len(stegostegopixels[0])

    message_full = False

    message = ''
    while not message_full and len(message) != message_length:
        for string in range(len_stegopixels):
            for pixel in range(0, len_stegopixels_length, 2):
                if len(message) == message_length: 
                    message_full = True
                    break

                first_stegopixel = int(stegostegopixels[string][pixel][colour])
                second_stegopixel = int(stegostegopixels[string][pixel + 1][colour])

                difference = first_stegopixel - second_stegopixel
                difference_abs = abs(difference)
                for n in range(3, 8):
                    if difference_abs > 2**n:
                        n += 1
                    elif difference_abs < 2**n:
                        if n == 3:
                            interval = (0, 7)
                        else:
                            interval = (2**(n-1), 2**n)
                        break
                    elif difference_abs == 2**n:
                        interval = (2**n, 2**(n+1))
                        break

                bits_available = int(math.log((interval[1] - interval[0] + 1), 2))

                bits_decimal = abs(first_stegopixel - second_stegopixel) - interval[0]
                bits = bin(bits_decimal)[2:]

                if len(bits) < bits_available:
                    bits = '0'*(bits_available-len(bits)) + bits
                message = bits + message

                if len(message) >= message_length:
                    message_full = True
                    extracted_bits = message[-message_length:]
                    return extracted_bits

    extracted_bits = message[-message_length:]
    return extracted_bits