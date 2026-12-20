use crate::{
    backend::{cpu::CPU, tensor::pooling::Pooling, Backend},
    tensor::{
        datatype::DataType, pooling::pooling_output_shape, tensor_struct::get_strides, Tensor,
    },
};

impl Pooling for CPU
where
    Self: Backend,
{
    #[allow(non_snake_case)]
    fn max_pool2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        kernel_size: (usize, usize),
        strides: (usize, usize),
        dilations: (usize, usize),
    ) -> (Tensor<4, T, Self>, Tensor<4, usize, Self>)
    where
        T: DataType,
    {
        let [B, H_out, W_out, C] =
            pooling_output_shape(batch_inputs.shape(), kernel_size, strides, dilations);
        let out_shape = [B, H_out, W_out, C];
        let data_strides = get_strides(&out_shape);
        let no_elements = out_shape.iter().product();

        let mut data = Vec::with_capacity(no_elements);
        let mut indices = Vec::with_capacity(no_elements);

        for b in 0..B {
            for h_out in 0..H_out {
                for w_out in 0..W_out {
                    for c in 0..C {
                        let mut max = T::MIN;
                        let mut index = 0;

                        for h_k in 0..kernel_size.0 {
                            for w_k in 0..kernel_size.1 {
                                let i = h_out * strides.0 + h_k * dilations.0;
                                let j = w_out * strides.1 + w_k * dilations.1;
                                let x = batch_inputs[&[b, i, j, c]];

                                if x > max {
                                    max = x;
                                    index = h_k * kernel_size.1 + w_k;
                                }
                            }
                        }

                        data.push(max);
                        indices.push(index);
                    }
                }
            }
        }

        (
            Tensor::with_data(&out_shape, &data_strides, 0, data.into()),
            Tensor::with_data(&out_shape, &data_strides, 0, indices.into()),
        )
    }
}
