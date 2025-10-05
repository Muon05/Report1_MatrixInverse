from typing import List, Tuple

Number = float

def read_matrix() -> List[List[Number]]:
    """Requirement 1: Prompt user for n and matrix rows; return as 2D list of floats."""
    while True:
        try:
            n = int(input("정수 n (행/열 크기)을 입력하세요: ").strip())
            if n <= 0:
                print("n은 양의 정수여야 합니다.")
                continue
            break
        except ValueError:
            print("정수를 입력하세요.")
    A: List[List[Number]] = []
    print(f"{n}×{n} 행렬의 각 행을 공백으로 구분하여 입력하세요.")
    for i in range(n):
        while True:
            row_str = input(f"{i+1}번째 행: ").strip()
            try:
                row = [float(x) for x in row_str.split()]
                if len(row) != n:
                    print(f"{n}개의 숫자를 입력해야 합니다. 다시 입력하세요.")
                    continue
                A.append(row)
                break
            except ValueError:
                print("숫자만 입력하세요. 다시 시도하세요.")
    return A

def pretty_matrix(M: List[List[Number]], width: int = 10, prec: int = 6) -> str:
    fmt = f"{{:>{width}.{prec}f}}"
    lines = []
    for r in M:
        lines.append(" ".join(fmt.format(x) for x in r))
    return "\n".join(lines)

def identity(n: int) -> List[List[Number]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

def matmul(A: List[List[Number]], B: List[List[Number]]) -> List[List[Number]]:
    n = len(A)
    m = len(A[0])
    p = len(B[0])
    # assume dimensions are valid (A nxm, B mxp)
    C = [[0.0]*p for _ in range(n)]
    for i in range(n):
        for k in range(m):
            aik = A[i][k]
            for j in range(p):
                C[i][j] += aik * B[k][j]
    return C

def nearly_equal(a: Number, b: Number, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))

def matrices_equal(A: List[List[Number]], B: List[List[Number]], tol: float = 1e-9) -> bool:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    for i in range(len(A)):
        for j in range(len(A[0])):
            if not nearly_equal(A[i][j], B[i][j], tol):
                return False
    return True

# ---------------------- Determinant via expansion (recursive minors) ----------------------

def minor(matrix: List[List[Number]], row: int, col: int) -> List[List[Number]]:
    return [ [matrix[i][j] for j in range(len(matrix)) if j != col]
             for i in range(len(matrix)) if i != row ]

def determinant_recursive(matrix: List[List[Number]]) -> Number:
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
    det = 0.0
    # Laplace expansion along first row
    for j in range(n):
        sign = -1.0 if (j % 2 == 1) else 1.0
        det += sign * matrix[0][j] * determinant_recursive(minor(matrix, 0, j))
    return det

def cofactor_matrix(A: List[List[Number]]) -> List[List[Number]]:
    n = len(A)
    C = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sign = -1.0 if (i + j) % 2 == 1 else 1.0
            C[i][j] = sign * determinant_recursive(minor(A, i, j))
    return C

def transpose(M: List[List[Number]]) -> List[List[Number]]:
    return [list(row) for row in zip(*M)]

def inverse_via_adjugate(A: List[List[Number]], zero_tol: float = 1e-12) -> Tuple[List[List[Number]], Number]:
    """Requirement 2: Inverse via adj(A)/det(A); return (A_inv, det)."""
    det = determinant_recursive(A)
    if abs(det) <= zero_tol:
        raise ValueError("역행렬이 존재하지 않습니다 (determinant == 0).")
    C = cofactor_matrix(A)
    adj = transpose(C)
    n = len(A)
    inv = [[adj[i][j] / det for j in range(n)] for i in range(n)]
    return inv, det

# ---------------------- Gauss-Jordan elimination ----------------------

def gauss_jordan_inverse(A: List[List[Number]], zero_tol: float = 1e-12) -> List[List[Number]]:
    """Requirement 3: Inverse via Gauss-Jordan; raise if singular."""
    n = len(A)
    # Make augmented matrix [A | I]
    aug = [row[:] + identity(n)[i] for i, row in enumerate(A)]
    # Forward elimination
    for col in range(n):
        # Pivot: find row with max abs value in this column at/below col
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) <= zero_tol:
            raise ValueError("역행렬이 존재하지 않습니다 (singular matrix in Gauss-Jordan).")
        # Swap to current row if needed
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        # Normalize pivot row
        pivot = aug[col][col]
        inv_pivot = 1.0 / pivot
        for j in range(2*n):
            aug[col][j] *= inv_pivot
        # Eliminate other rows
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) > 0.0:
                for j in range(2*n):
                    aug[r][j] -= factor * aug[col][j]
    # Extract right half as inverse
    inv = [row[n:] for row in aug]
    return inv

# ---------------------- Helpers: verification & printing ----------------------

def verify_inverse(A: List[List[Number]], Ainv: List[List[Number]], tol: float = 1e-7) -> Tuple[bool, float]:
    n = len(A)
    I_est = matmul(A, Ainv)
    # compute max abs(I_est - I)
    err = 0.0
    for i in range(n):
        for j in range(n):
            target = 1.0 if i == j else 0.0
            err = max(err, abs(I_est[i][j] - target))
    return err <= tol, err

def run_interactive():
    A = read_matrix()
    n = len(A)
    print("\n입력 행렬 A:")
    print(pretty_matrix(A))
    print("\n[행렬식/여부 확인] 역행렬 (adj(A)/det(A)) 계산 중...")
    try:
        inv1, detA = inverse_via_adjugate(A)
        ok1, err1 = verify_inverse(A, inv1)
        print(f"det(A) = {detA:.6f}")
        print("A^{-1} (행렬식 기반):")
        print(pretty_matrix(inv1))
        print(f"검증: A * A^{-1} ≈ I ? {'OK' if ok1 else 'FAIL'} (max error={err1:.2e})")
    except ValueError as e:
        print(f"[오류] {e}")
        inv1 = None

    print("\n[가우스-조던] 역행렬 계산 중...")
    try:
        inv2 = gauss_jordan_inverse(A)
        ok2, err2 = verify_inverse(A, inv2)
        print("A^{-1} (가우스-조던):")
        print(pretty_matrix(inv2))
        print(f"검증: A * A^{-1} ≈ I ? {'OK' if ok2 else 'FAIL'} (max error={err2:.2e})")
    except ValueError as e:
        print(f"[오류] {e}")
        inv2 = None

    # Requirement 4: Compare the two results when both exist
    if inv1 is not None and inv2 is not None:
        same = matrices_equal(inv1, inv2, tol=1e-7)
        print("\n[비교 결과] 두 방법으로 계산한 역행렬은 {}합니다.".format("동일(허용 오차 내)" if same else "서로 다릅니다"))
    else:
        print("\n[비교 결과] 한 방법에서 역행렬 계산이 실패하여 비교할 수 없습니다.")

# ---------------------- Demo runs for the report ----------------------

def demo_runs() -> str:
    cases = [
        # Non-singular small
        [[4, 7],[2, 6]],
        # 3x3 non-singular
        [[1,2,3],[0,1,4],[5,6,0]],
        # 3x3 non-singular (random-like)
        [[2,5,7],[6,3,4],[5,-2,-3]],
        # Singular case to test error handling
        [[1,2],[2,4]],
    ]
    logs = []
    for idx, A in enumerate(cases, 1):
        logs.append(f"\n=== 테스트 케이스 {idx} ===")
        logs.append("A =\n" + pretty_matrix(A, prec=3))
        try:
            inv1, detA = inverse_via_adjugate(A)
            ok1, err1 = verify_inverse(A, inv1)
            logs.append(f"[행렬식] det(A) = {detA:.6f}")
            logs.append("[행렬식] A^{-1} =\n" + pretty_matrix(inv1, prec=6))
            logs.append(f"[행렬식] 검증 OK={ok1}, max error={err1:.2e}")
        except ValueError as e:
            logs.append(f"[행렬식] 오류: {str(e)}")
        try:
            inv2 = gauss_jordan_inverse(A)
            ok2, err2 = verify_inverse(A, inv2)
            logs.append("[가우스-조던] A^{-1} =\n" + pretty_matrix(inv2, prec=6))
            logs.append(f"[가우스-조던] 검증 OK={ok2}, max error={err2:.2e}")
        except ValueError as e:
            logs.append(f"[가우스-조던] 오류: {str(e)}")
        # Compare when both worked
        if 'inv1' in locals() and 'inv2' in locals() and inv1 is not None and inv2 is not None:
            same = matrices_equal(inv1, inv2, tol=1e-7)
            logs.append(f"[비교] 두 결과 동일? {same}")
        # Clean up locals for next case
        if 'inv1' in locals(): del inv1
        if 'inv2' in locals(): del inv2
    return "\n".join(logs)

if __name__ == "__main__":
    # If run with no args: interactive mode (Requirement 1-4)
    # If run with arg 'demo': run demo cases and save to file
    import sys
    if len(sys.argv) > 1 and sys.argv[1].lower() == "demo":
        print(demo_runs())
    else:
        run_interactive()
