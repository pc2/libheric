#include <potential_evaluator.h>

#include <cmath>

#include <libint2/boys.h>

namespace libheric
{
    static const libint2::FmEval_Chebyshev7<double>& boys_eval()
    {
        static const libint2::FmEval_Chebyshev7<double> eval(4 * MAX_AM);
        return eval;
    }

    potential_evaluator::potential_evaluator(double omega, double cutoff_radius,
                                             double scale_coulomb, double scale_longrange,
                                             double scale_gaussian)
        : total_am(0),
          omega(omega),
          omega2(omega * omega),
          cutoff_radius(cutoff_radius),
          scale_coulomb(scale_coulomb),
          scale_longrange(scale_longrange),
          scale_gaussian(scale_gaussian)
    {
    }

    potential_evaluator::~potential_evaluator() {}

    void potential_evaluator::set_quartet_class(int la, int lb, int lc, int ld)
    {
        this->total_am = la + lb + lc + ld;
    }

    void coulomb_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double T = rho * PQ2;
        boys_eval().eval(G, T, total_am);
        const double scale = prefactor * two_pi * (1.0 / rho);
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
            G[am_idx] *= scale;
    }

    void short_range_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double scale_coul = prefactor * two_pi * (1.0 / rho);
        boys_eval().eval(G, T, total_am);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] -= scale * F_theta[am_idx];
            G[am_idx] *= scale_coul;
            scale *= theta2;
        }
    }

    std::unique_ptr<potential_evaluator> make_potential_evaluator(potential_operator op, double omega,
                                                                  double cutoff_radius,
                                                                  double scale_coulomb,
                                                                  double scale_longrange,
                                                                  double scale_gaussian)
    {
        switch(op)
        {
            case potential_operator::coulomb:
                return std::make_unique<coulomb_evaluator>(omega, cutoff_radius, scale_coulomb, scale_longrange,
                                                           scale_gaussian);
            case potential_operator::short_range:
                return std::make_unique<short_range_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                               scale_longrange, scale_gaussian);
            default:
                return nullptr;
        }
    }
}
