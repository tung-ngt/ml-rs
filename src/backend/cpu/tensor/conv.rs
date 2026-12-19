use crate::{
    backend::{cpu::CPU, tensor::conv::Conv},
    tensor::{
        conv::conv_output_shape,
        temp::{datatype::DataType, Tensor},
    },
};

impl Conv for CPU {
    #[allow(non_snake_case)]
    fn conv2d<T>(
        batch_images: &Tensor<4, T, Self>,
        kernels: &Tensor<4, T, Self>,
        strides: (usize, usize),
    ) -> Tensor<4, T, Self>
    where
        T: DataType,
    {
        let &[_, H_k, W_k, _C_k] = kernels.shape();
        let &[_, _, _, C_in] = batch_images.shape();
        let out_shape = conv_output_shape(batch_images.shape(), kernels.shape(), strides);
        let [B, H_out, W_out, C_out] = out_shape;

        let mut data = Vec::with_capacity(out_shape.iter().product());

        for b in 0..B {
            for h_out in 0..H_out {
                for w_out in 0..W_out {
                    for c_out in 0..C_out {
                        let mut pixel_sum = T::ZERO;

                        for h_k in 0..H_k {
                            for w_k in 0..W_k {
                                for c_in in 0..C_in {
                                    pixel_sum += batch_images[&[
                                        b,
                                        h_out * strides.0 + h_k,
                                        w_out * strides.1 + w_k,
                                        c_in,
                                    ]] * kernels[&[c_out, h_k, w_k, c_in]];
                                }
                            }
                        }

                        data.push(pixel_sum);
                    }
                }
            }
        }

        Tensor::<4, T, Self>::with_data(
            &out_shape,
            &Tensor::<4, T, Self>::get_strides(&out_shape),
            0,
            data.into(),
        )
    }
}
