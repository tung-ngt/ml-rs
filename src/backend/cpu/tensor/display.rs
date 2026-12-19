use std::fmt;

use crate::{
    backend::{cpu::CPU, tensor::display::TensorDisplay},
    tensor::temp::{datatype::DataType, Tensor},
};

impl TensorDisplay for CPU {
    fn print_vector<T>(vector: &Tensor<1, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display,
    {
        let precision = f.precision().unwrap_or(2);
        let padding = f.width().unwrap_or(0);
        let padding = " ".repeat(padding);
        let &[rows] = vector.shape();

        writeln!(f, "[")?;
        for i in 0..rows {
            writeln!(
                f,
                "{padding}  {cell:.precision$}",
                padding = padding,
                cell = vector[i],
                precision = precision
            )?;
        }
        write!(f, "{padding}] ({},)", rows)?;
        Ok(())
    }

    fn print_matrix<T>(matrix: &Tensor<2, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display,
    {
        let precision = f.precision().unwrap_or(2);
        let padding = f.width().unwrap_or(0);
        let padding = " ".repeat(padding);
        let &[rows, cols] = matrix.shape();

        writeln!(f, "[")?;
        for i in 0..rows {
            write!(f, "{padding}  ")?;
            for j in 0..cols {
                write!(
                    f,
                    "{cell:.precision$} ",
                    cell = matrix[(i, j)],
                    precision = precision
                )?;
            }
            writeln!(f)?;
        }
        write!(f, "{padding}] ({}x{})", rows, cols)?;
        Ok(())
    }

    fn print_tensor3<T>(matrix: &Tensor<3, T, Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        T: DataType + fmt::Display,
    {
        let precision = f.precision().unwrap_or(2);
        let padding = f.width().unwrap_or(0);
        let padding = " ".repeat(padding);
        let &[rows, cols, channels] = matrix.shape();

        writeln!(f, "[")?;
        for i in 0..rows {
            write!(f, "{padding}  ")?;
            for j in 0..cols {
                write!(f, "[")?;
                for k in 0..channels {
                    write!(
                        f,
                        "{cell:.precision$} ",
                        cell = matrix[(i, j, k)],
                        precision = precision
                    )?;
                }
                write!(f, "]")?;
            }
            writeln!(f)?;
        }
        write!(f, "{padding}] ({}x{}x{})", rows, cols, channels)?;
        Ok(())
    }
}
