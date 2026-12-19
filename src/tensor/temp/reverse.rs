use crate::{
    backend::tensor::reverse::Reverse,
    tensor::temp::{datatype::DataType, Tensor},
};

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Reverse,
{
    pub fn reverse(&self, reverse_dims: &[usize]) -> Tensor<D, T, B> {
        B::reverse(self, reverse_dims)
    }
    pub fn reverse_all(&self) -> Tensor<D, T, B> {
        B::reverse_all(self)
    }
}

#[cfg(test)]
mod test {
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn reverse() {
        let a: Tensor<_, _, CPU> = temp_tensor!(2, 3, 4 => [
             1.0, 2.0, 3.0, 4.0,  5.0, 6.0, 7.0, 8.0,  9.0,10.0,11.0,12.0,
            13.0,14.0,15.0,16.0, 17.0,18.0,19.0,20.0, 21.0,22.0,23.0,24.0
        ]);

        let a_reverse = a.reverse(&[0]);
        let b = temp_tensor!(2, 3, 4 => [
            13.0,14.0,15.0,16.0, 17.0,18.0,19.0,20.0, 21.0,22.0,23.0,24.0,
             1.0, 2.0, 3.0, 4.0,  5.0, 6.0, 7.0, 8.0,  9.0,10.0,11.0,12.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[1]);
        let b = temp_tensor!(2, 3, 4 => [
             9.0,10.0,11.0,12.0,  5.0, 6.0, 7.0, 8.0,  1.0, 2.0, 3.0, 4.0,
            21.0,22.0,23.0,24.0, 17.0,18.0,19.0,20.0, 13.0,14.0,15.0,16.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[2]);
        let b = temp_tensor!(2, 3, 4 => [
             4.0, 3.0, 2.0, 1.0,  8.0, 7.0, 6.0, 5.0, 12.0,11.0,10.0, 9.0,
            16.0,15.0,14.0,13.0, 20.0,19.0,18.0,17.0, 24.0,23.0,22.0,21.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[0, 1]);
        let b = temp_tensor!(2, 3, 4 => [
            21.0,22.0,23.0,24.0, 17.0,18.0,19.0,20.0, 13.0,14.0,15.0,16.0,
             9.0,10.0,11.0,12.0,  5.0, 6.0, 7.0, 8.0,  1.0, 2.0, 3.0, 4.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[1, 0]);
        let b = temp_tensor!(2, 3, 4 => [
            21.0,22.0,23.0,24.0, 17.0,18.0,19.0,20.0, 13.0,14.0,15.0,16.0,
             9.0,10.0,11.0,12.0,  5.0, 6.0, 7.0, 8.0,  1.0, 2.0, 3.0, 4.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[2, 0]);
        let b = temp_tensor!(2, 3, 4 => [
            16.0,15.0,14.0,13.0, 20.0,19.0,18.0,17.0, 24.0,23.0,22.0,21.0,
             4.0, 3.0, 2.0, 1.0,  8.0, 7.0, 6.0, 5.0, 12.0,11.0,10.0, 9.0
        ]);
        assert!(a_reverse == b);

        let a_reverse = a.reverse(&[2, 0, 1]);
        let b = temp_tensor!(2, 3, 4 => [
            24.0,23.0,22.0,21.0, 20.0,19.0,18.0,17.0, 16.0,15.0,14.0,13.0,
            12.0,11.0,10.0, 9.0,  8.0, 7.0, 6.0, 5.0,  4.0, 3.0, 2.0, 1.0
        ]);
        assert!(a_reverse == b);
    }

    #[test]
    fn reverse_all() {
        let a: Tensor<_, _, CPU> = temp_tensor!(2, 3, 4 => [
             1.0, 2.0, 3.0, 4.0,  5.0, 6.0, 7.0, 8.0,  9.0,10.0,11.0,12.0,
            13.0,14.0,15.0,16.0, 17.0,18.0,19.0,20.0, 21.0,22.0,23.0,24.0
        ]);

        let b = a.reverse_all();

        let c = temp_tensor!(2, 3, 4 => [
            24.0,23.0,22.0,21.0, 20.0,19.0,18.0,17.0, 16.0,15.0,14.0,13.0,
            12.0,11.0,10.0, 9.0,  8.0, 7.0, 6.0, 5.0,  4.0, 3.0, 2.0, 1.0
        ]);

        assert!(b == c);
    }
}
