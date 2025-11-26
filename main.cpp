#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <Eigen/Sparse>
#include <Eigen/Dense>

// In this file I want to build a custom eigensolver for the quantum Ising model
// I think it would be best here to use the Eigen package and Lancoz-esque
// I know that this is Hermitian and all nice so everything should work as expected
// First thing would be the Hamiltonian - without a package this will be hard so will use Eigen

std::vector<double> linspace(double start, double end, int num) {
    std::vector<double> linspaced;
    if (num == 0) {
        return linspaced;
    }
    if (num == 1) {
        linspaced.push_back(start);
        return linspaced;
    }
    if (end < start){
        assert("Start must be before end");
    }
    double delta = (end - start) / (num - 1);
    for (int i = 0; i < num - 1; ++i) {
        linspaced.push_back(start + delta * i);
    }
    linspaced.push_back(end);
    return linspaced;
}

Eigen::SparseMatrix<double> kron(Eigen::SparseMatrix<double> A, Eigen::SparseMatrix<double> B) {
    typedef Eigen::Triplet<double> T;
    std::vector<T> triplets;

    for (int kA = 0; kA < A.outerSize(); ++kA) {
        for (Eigen::SparseMatrix<double>::InnerIterator itA(A,kA); itA; ++itA) {
            for (int kB = 0; kB < B.outerSize(); ++kB) {
                for (Eigen::SparseMatrix<double>::InnerIterator itB(B,kB); itB; ++itB) {
                    int row = itA.row()*B.rows() + itB.row();
                    int col = itA.col()*B.cols() + itB.col();
                    triplets.push_back(T(row, col, itA.value()*itB.value()));
                }
            }
        }
    }

    Eigen::SparseMatrix<double> C(A.rows()*B.rows(), A.cols()*B.cols());
    C.setFromTriplets(triplets.begin(), triplets.end());
    return C;
}

Eigen::SparseMatrix<double> build_hamiltonian(int n, double J_val, double H_val, double G_val){
    Eigen::SparseMatrix<double> I(2,2); 
    Eigen::SparseMatrix<double> X(2,2); 
    Eigen::SparseMatrix<double> Z(2,2); 

    I.insert(0,0)=1; I.insert(1,1)=1;
    X.insert(0,1)=1; X.insert(1,0)=1;
    Z.insert(0,0)=1; Z.insert(1,1)=-1;
    Eigen::SparseMatrix<double> H_total = Eigen::SparseMatrix<double>(pow(2,n), pow(2,n));
    for (int i = 0; i < n; ++i){
        std::vector<Eigen::SparseMatrix<double>> matrix_vector_ZZ(n, I);
        std::vector<Eigen::SparseMatrix<double>> matrix_vector_Z(n, I);
        std::vector<Eigen::SparseMatrix<double>> matrix_vector_X(n, I);
        matrix_vector_ZZ[i] = Z;
        matrix_vector_ZZ[(i + 1 + n) % n] = Z;

        matrix_vector_X[i] = X;
        matrix_vector_Z[i] = Z;

        Eigen::SparseMatrix<double> H_temp_ZZ(1,1);
        Eigen::SparseMatrix<double> H_temp_Z(1,1);
        Eigen::SparseMatrix<double> H_temp_X(1,1);
        H_temp_ZZ.insert(0,0) = 1;
        H_temp_Z.insert(0,0) = 1;
        H_temp_X.insert(0,0) = 1;
        for (auto M_ZZ : matrix_vector_ZZ){
            H_temp_ZZ = kron(M_ZZ, H_temp_ZZ);
        }
        for (auto M_X : matrix_vector_X){
            H_temp_X = kron(M_X, H_temp_X);
        }
        for (auto M_Z : matrix_vector_Z){
            H_temp_Z = kron(M_Z, H_temp_Z);
        }
        H_total += J_val*H_temp_ZZ;
        H_total += H_val*H_temp_Z;
        H_total += G_val*H_temp_X;
    }
    return H_total;
}

int main()
{
    std::cout << "Running Quantum Ising model" << std::endl;

    int n = 4; // Number of qubits

    // For the thesis, will need to test this over different G_val's and show the phase transition that is similar to the classical case    

    double J_val = -1.0; // So they align
    double H_val = 1.0;
    double G_val = 0.0;

    Eigen::SparseMatrix<double> H = build_hamiltonian(n, J_val, H_val, G_val);

    Eigen::MatrixXd H_dense = Eigen::MatrixXd(H);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(H_dense);
    
    double ground_energy = solver.eigenvalues()(0);
    Eigen::VectorXd ground_state = solver.eigenvectors().col(0);

    std::cout << "Ground state energy: " << ground_energy << "\n";
    std::cout << "Ground state vector:\n" << ground_state.transpose() << "\n";
    std::cout << "Done" << std::endl;
}




