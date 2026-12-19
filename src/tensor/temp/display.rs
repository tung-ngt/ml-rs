use std::fmt;

use crate::{
    backend::tensor::display::TensorDisplay,
    tensor::temp::{datatype::DataType, Tensor},
};

impl<T, B> fmt::Display for Tensor<1, T, B>
where
    T: DataType + fmt::Display,
    B: TensorDisplay,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        B::print_vector(self, f)
    }
}

impl<T, B> fmt::Display for Tensor<2, T, B>
where
    T: DataType + fmt::Display,
    B: TensorDisplay,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        B::print_matrix(self, f)
    }
}

impl<T, B> fmt::Display for Tensor<3, T, B>
where
    T: DataType + fmt::Display,
    B: TensorDisplay,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        B::print_tensor3(self, f)
    }
}

#[cfg(test)]
mod tensor_display_tests {
    use crate::{backend::cpu::CPU, tensor::temp::Tensor};

    #[test]
    fn print_matrix() {
        let a: Tensor<2, f32, CPU> = Tensor::identity(3);
        let expected_string = "[\n  1.00 0.00 0.00 \n  0.00 1.00 0.00 \n  0.00 0.00 1.00 \n] (3x3)";
        let formatted_string = format!("{}", a);
        assert!(
            expected_string == formatted_string,
            "Wrong format expeted:\n{}\ngot:\n{}",
            expected_string,
            formatted_string
        );
        //println!("a = {}", a);
    }

    #[test]
    fn print_vector() {
        let a: Tensor<_, _, CPU> = Tensor::vector_filled(5, 2f32);
        let expected_string = "[\n  2.00\n  2.00\n  2.00\n  2.00\n  2.00\n] (5,)";
        let formatted_string = format!("{}", a);
        assert!(
            expected_string == formatted_string,
            "Wrong format expeted:\n{}\ngot:\n{}",
            expected_string,
            formatted_string
        );
        //println!("a = {}", a);
    }
}
