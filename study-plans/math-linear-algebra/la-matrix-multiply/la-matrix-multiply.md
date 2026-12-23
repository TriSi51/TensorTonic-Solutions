# Matrix Multiply

A matrix product can describe two transformations applied in sequence. If $B$ turns measurements into features and $A$ turns features into scores, the product $C=AB$ maps the original measurements directly to scores.

## The shared dimension connects the tables

An $m\times k$ matrix $A$ has $k$ entries in each row. A $k\times n$ matrix $B$ has $k$ entries in each column. Their dot product gives a single number for each row and column pair. The result has shape $m\times n$.

Consider two rows of weights and three columns of observations.

$$
A=\begin{pmatrix}1&2\\0&1\end{pmatrix}
$$

$$
B=\begin{pmatrix}3&4&5\\1&0&2\end{pmatrix}
$$

The first row and third column give $1(5)+2(2)=9$. The second row of $A$ selects the second row of $B$ unchanged.

$$
AB=\begin{pmatrix}5&4&9\\1&0&2\end{pmatrix}
$$

## Order changes the transformation

With column vectors, $ABx$ applies $B$ to $x$ first. Reversing the matrices above would require pairing three entries with two, so $BA$ is undefined. Even when both products exist and have the same shape, the order can change the result. Scaling only the horizontal axis before a rotation has a different effect from scaling it afterward.

The identity matrix $I$ has ones on its main diagonal and zeros elsewhere. Each row selects one coordinate unchanged, so multiplying by an identity of the appropriate size preserves the original matrix.

## Common mistakes to avoid

- **Multiplying entries at identical positions** computes a Hadamard product, which has different shape requirements.
- **Matching the outer dimensions** ignores the lengths of the vectors being paired.
- **Using two rows** replaces a column of the second matrix with a different set of values.