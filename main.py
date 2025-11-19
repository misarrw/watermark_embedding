from pvd import *
from experiments import *
from efficiency import *
import random


while True:
    operation = input('Choose an operation you want to implement:\n1. Embedding\n2. Extraction\n3. Experiments\nEnter a number between 1, 2, 3 only: ')
    if operation == '1':
        image = input('\nEnter the path to or the name of your image you want to embed a message in: ')
        message = input('\nEnter the watermark you want to embed: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\n Enter a number between 1, 2, 3 only: ')
        path, mse, rmse, psnr, ssim_value = embedding(image=image, message=message, option=option)
        print(f'\nMSE: {mse}\nRMSE: {rmse}\nPSNR: {psnr}\nSSIM: {ssim_value}')
        print(f'\nYour stegoimage is in the new_{image} file\n\n\n')
    
    elif operation == '2':
        stegoimage = input('\nEnter the path to or the name of your image you want to extract a message from: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\n Enter a number between 1, 2, 3 only: ')
        message_length = int(input('\nEnter the length of your message you want to extract: '))
        extracted_message = extraction(stegoimage=stegoimage, option=option, message_length=message_length)
        print(f'\nYour extracted message: {extracted_message}\n\n\n')

    elif operation == '3':
        experiment = input('\nChoose an experiment you want to do:\n1. Embedding a maximum available information\n2. Embedding different amounts of information\n3. Extracting embedded info in the absense of post-processing and in the presence of one\n Enter a number between 1, 2, 3 only: ')

        image = input('\nEnter the path to or the name of your image you want to embed a message in: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\n Enter a number between 1, 2, 3 only: ')
        if experiment == '1':
            message = calculate_maximum_info(image=image, option=option)
            _, mse, rmse, psnr, ssim_value = embedding(image=image, message=message, option=option)

            print(f'\nMSE: {mse}\nRMSE: {rmse}\nPSNR: {psnr}\nSSIM: {ssim_value}\n\n')

        elif experiment == '2':
            percentages = [0.1, 0.3, 0.5, 0.7, 0.9]
            maximum_info = len((calculate_maximum_info(image=image, option=option)))
            for percentage in percentages:
                bits_length = int(percentage * maximum_info)
                message = ''.join(str(random.randint(0, 1)) for _ in range (bits_length))
                _, mse, rmse, psnr, ssim_value = embedding(image=image, message=message, option=option)

                print(f'\nFor {bits_length} bits:\nMSE: {mse}\nRMSE: {rmse}\nPSNR: {psnr}\nSSIM: {ssim_value}\n\n')

        elif experiment == '3':
            message = input('\nEnter the message you want to embed: ')
            embedding(image=image, message=message, option=option)
            test_robustness(image='new_'+image, message=message, option=option)
            print()