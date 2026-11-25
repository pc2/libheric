#ifndef __LIBHERIC_POTENTIAL_EVALUATOR_H__
#define __LIBHERIC_POTENTIAL_EVALUATOR_H__

#include <constants.h>

#include <memory>

namespace libheric
{
    class potential_evaluator
    {
    public:
        potential_evaluator(double omega, double cutoff_radius, double scale_coulomb, double scale_longrange,
                            double scale_gaussian);
        virtual ~potential_evaluator();
        void set_quartet_class(int la, int lb, int lc, int ld);
        virtual void evaluate(double* G, double rho, double PQ2, double prefactor) = 0;
    protected:
        int total_am;
        double omega, omega2, cutoff_radius, scale_coulomb, scale_longrange, scale_gaussian;
    };

    class coulomb_evaluator : public potential_evaluator
    {
    public:
        using potential_evaluator::potential_evaluator;
        virtual void evaluate(double* G, double rho, double PQ2, double prefactor) override;
    };

    class short_range_evaluator : public potential_evaluator
    {
    public:
        using potential_evaluator::potential_evaluator;
        virtual void evaluate(double* G, double rho, double PQ2, double prefactor) override;
    private:
        double F_theta[4 * MAX_AM + 1];
    };

    std::unique_ptr<potential_evaluator> make_potential_evaluator(potential_operator op, double omega,
                                                                  double cutoff_radius,
                                                                  double scale_coulomb,
                                                                  double scale_longrange,
                                                                  double scale_gaussian);
}
#endif
