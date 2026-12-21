# Vision Encoder-Decoder

A convolutional autoencoder in PyTorch, trained on CIFAR-100. It compresses 32×32 RGB images into a compact 64×4×4 latent representation and reconstructs them. The trained decoder is also used to generate images from random latent vectors.

## Results

### Reconstruction

The model encodes a 32×32 image into a latent tensor and decodes it back.

| Original | Reconstructed |
|:---:|:---:|
| <img src="data/test_data/apple_32x32_original.png" width="150"> | <img src="data/test_data/apple_32x32_decoded.png" width="150"> |

### Random generation

Feeding random latent tensors of shape `[64, 4, 4]` into the decoder produces the images below. Since this is a plain autoencoder (not a VAE), its latent space is not trained to be smooth or structured. Random samples therefore tend to look abstract or blurry rather than realistic.

<table>
  <tr>
    <td align="center"><img src="data/generated_images/generated_0.png" width="100"><br>0</td>
    <td align="center"><img src="data/generated_images/generated_1.png" width="100"><br>1</td>
    <td align="center"><img src="data/generated_images/generated_2.png" width="100"><br>2</td>
    <td align="center"><img src="data/generated_images/generated_3.png" width="100"><br>3</td>
    <td align="center"><img src="data/generated_images/generated_4.png" width="100"><br>4</td>
  </tr>
  <tr>
    <td align="center"><img src="data/generated_images/generated_5.png" width="100"><br>5</td>
    <td align="center"><img src="data/generated_images/generated_6.png" width="100"><br>6</td>
    <td align="center"><img src="data/generated_images/generated_7.png" width="100"><br>7</td>
    <td align="center"><img src="data/generated_images/generated_8.png" width="100"><br>8</td>
    <td align="center"><img src="data/generated_images/generated_9.png" width="100"><br>9</td>
  </tr>
</table>

All generated images are stored in `data/generated_images/`.


- Turn it into a **Variational Autoencoder (VAE)** so random sampling produces more coherent images
- Add skip connections or a deeper network for sharper reconstructions
- Track
