% Return a K-by-N kernel matrix for K centers and N samples.
% Use eps for the Gaussian width and k for the polyharmonic order.

function Y = rbf( X,C, type, eps, k )
type = lower(type);
if(~exist('eps','var') || isempty(eps))
    eps = 1;
end
if(~exist('k','var') || isempty(k))
    k = 1;
end

Cbig = C;
Y = zeros(size(C,2),size(X,2));
for i = 1:size(Cbig,2)
    C = Cbig(:,i);
    C = repmat( C,1, size(X,2) );
    r_squared = sum( (X - C).^2 );
    switch type
        case 'thinplate'
            y = r_squared.*log(sqrt(r_squared));
            
            y(isnan(y)) = 0;
        case 'gauss'
            y = exp(-eps^2*r_squared);
        case 'invquad'
            y = 1 ./ (1+eps^2*r_squared);
        case 'invmultquad'
            
            y = 1 ./ sqrt((1+eps^2*r_squared));
        case 'polyharmonic'
            y = r_squared.^(k/2).*log(sqrt(r_squared));
            y(isnan(y)) = 0;
        otherwise
                error('RBF type not recognize')
    end
    Y(i,:) = y;
end
