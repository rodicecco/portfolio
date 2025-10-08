import requests
import pandas as pd
import seaborn as sns
import numpy as np
from scipy.optimize import minimize
from matplotlib import pyplot as plt

#Class to get data from EODHD
class Data:

    def __init__(self, tickers:list):

        self.params = {'api_token':' 62cb6d4b152f86.30923161', 
                       'fmt':'json', 
                       'order': 'a'}
        
        self.url = 'https://eodhd.com/api/eod/'
        self.tickers = tickers
        self.frame = None

    def get_data(self):
        datalis = []
        for ticker in self.tickers:
            resp = requests.get(self.url + ticker, params=self.params)
            temp = pd.DataFrame(resp.json())
            temp.index = pd.to_datetime(temp['date'])
            temp = pd.to_numeric(temp['adjusted_close'])
            temp.name = ticker
            datalis.append(temp)
            
        self.frame = pd.concat(datalis, axis=1).sort_index()
        return self.frame

class Portfolio(Data):

    def __init__(self, symbols:list, rf=0.041):
        self.symbols = symbols
        self.api_key = '0O39S35AVYSYIRLS'
        self.main_url = 'https://www.alphavantage.co/query?'
        self.rf = rf
        
        Data.__init__(self, symbols)

        self.returns = None
        self.metrics = None
        self.correl = None
        self.covariance = None

        self.get_equal_weights()
        self.portfolio_volatility(self.equal_weights)
        self.portfolio_return(self.equal_weights)

    #Calculate equal weights
    def get_equal_weights(self):
        n = len(self.symbols)
        weights = 1/n
        self.equal_weights = np.repeat(weights, n) 
        return self.equal_weights
    

    #Return api data if initialized, otherrwise get data
    def get_historical(self):
        if self.frame is not None:
            return self.frame
        else:
            self.get_data()
            return self.frame
    
    #Calculate portfolio volatility
    def portfolio_volatility(self, weights):
        w = weights
        covariance =  self.get_covariance()
        self.variance = w.T @ covariance @ w
        self.volatility = np.sqrt(self.variance)
        self.ann_volatility = self.volatility * np.sqrt(252)
        return self.ann_volatility

    #Calculate portfolio return    
    def portfolio_return(self, weights):
        self.get_metrics()
        w = weights
        self.ann_return = w.T @ self.metrics['Annualized Mean']
        return self.ann_return 

    #Calculate Sharpe ratio
    def portfolio_sharpe(self, weights):
        ann_return = self.portfolio_return(weights)
        volatility = self.portfolio_volatility(weights)
        self.sharpe = (ann_return - self.rf) / volatility
        return self.sharpe
    
    def neg_sharpe(self, weights):
        return -self.portfolio_sharpe(weights)

    def no_short_constraint(self, weights):
        return np.sum(weights) - 1

    def return_consstraint(self, weights, target_return):
        return self.portfolio_return(weights) - target_return

    def solve(self, targe_return):
        constraints = ({'type': 'eq', 'fun': self.no_short_constraint},
                       {'type': 'eq', 'fun': self.return_consstraint, 'args': (targe_return,)})
        bounds = [(0, 1) for _ in range(len(self.symbols))]
        x0 = self.get_equal_weights()

        sol = minimize(self.portfolio_volatility, 
                       x0 =x0, 
                       method='SLSQP', 
                       bounds=bounds,
                       constraints=constraints)
        
        return sol
        
    def optimize(self):
        constraints = ({'type': 'eq', 'fun': self.no_short_constraint})
        bounds = [(0, 1) for _ in range(len(self.symbols))]
        x0 = self.get_equal_weights()

        opt = minimize(self.neg_sharpe, 
                       x0 =x0, 
                       method='SLSQP', 
                       bounds=bounds,
                       constraints=constraints)
        
        self.weights = opt.x

        return opt
        
    def efficient_frontier(self):
        target_returns = np.linspace(self.min_return, self.max_return, 100)
        eff_portfolios = pd.DataFrame(columns = [f'w_{sym}' for sym in self.symbols] + ['Sharpe', 'Volatility', 'Optimal'])

        for target in target_returns:
            sol = self.solve(target)
            x = sol.x
            sharpe = self.portfolio_sharpe(x)
            volatility = self.portfolio_volatility(x)
            entry = list(x) + [sharpe, volatility, 0]
            eff_portfolios.loc[target] = entry

        opt = self.optimize()
        x = opt.x
        sharpe = self.portfolio_sharpe(x)
        volatility = self.portfolio_volatility(x)
        entry = list(x) + [sharpe, volatility, 1]
        eff_portfolios.loc[self.portfolio_return(x)] = entry

        eff_portfolios = eff_portfolios.sort_index()

        return eff_portfolios
        
    #Calculate discrete returns; access data if not initialized
    def get_returns(self):

        if self.returns is not None:
            return self.returns
        else:
            self.get_historical()
            self.returns = self.frame.pct_change()
            return self.returns
    
    #Calculate standard metrics from discrete returns; access returns if not initalized    
    def get_metrics(self):
        if self.metrics is not None:
            return self.metrics
        else:
            self.get_returns()
            metrics = pd.DataFrame()
            metrics['Mean'] = self.returns.mean()
            metrics['Annualized Mean'] = self.returns.mean() * 252
            metrics['Volatility'] = self.returns.std()
            metrics['Annualized Volatility'] = self.returns.std() * (252 ** 0.5)
            metrics['Skew'] = self.returns.skew()
            metrics['Kurtosis'] = self.returns.kurtosis()
            metrics['Excess Kurtosis'] = self.returns.kurtosis() - 3
            metrics['Min'] = self.returns.min()
            metrics['Max'] = self.returns.max()
            self.metrics = metrics
            self.min_return = metrics['Annualized Mean'].min()
            self.max_return = metrics['Annualized Mean'].max()

            return self.metrics

    def backtest(self):
        w = self.weights
        returns = self.get_returns()
        portfolio_returns = returns @ w
        cumulative_returns = (1 + portfolio_returns).cumprod() - 1
        indexed_returns = (1 + returns).cumprod() - 1
        indexed_returns['Portfolio'] = cumulative_returns
        return indexed_returns

    
    #Produce correlation matrix; access returns if not initialized
    def get_corrl(self):
        if self.correl is not None:
            return self.correl
        else:
            self.get_returns()
            self.correl = self.returns.corr()
            return self.correl

    #Produce correlation matrix; access returns if not initialized
    def get_covariance(self):
        if self.covariance is not None:
            return self.covariance
        else:
            self.get_returns()
            self.covariance = self.returns.cov()
            return self.covariance

    #Plot returns correlations matrix
    def plot_correl(self):
        returns = self.get_returns()
        fig = sns.pairplot(returns, height=3, aspect=1.5, corner=False)
        return fig

    #Plot heatmap of correlation matrix
    def plot_heat(self):
        correl = self.get_corrl()
        fig = sns.heatmap(correl, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        return fig
    
    def plot_backtest(self):
        back = self.backtest()
        fig, ax= plt.subplots(figsize=(10, 8))
        ax.plot(back['Portfolio'], label='Portfolio', color='black', linewidth=1)

        for col in back.columns:
            if col != 'Portfolio':
                ax.plot(back[col], label=col, alpha=0.5, linewidth=0.8)

        ax.legend()
        plt.title('Portfolio Backtest vs. Individual Assets')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Returns')
        return fig
    
    def plot_efficient_frontier(self):
        eff = self.efficient_frontier()
        fig, ax= plt.subplots(figsize=(10, 8))
        ax.plot(eff['Volatility'], eff.index, marker='o', markersize=0)
        ax.plot(eff.loc[eff['Optimal'] == True]['Volatility'], eff.loc[eff['Optimal'] == True].index, marker='o', color='#06005A', markersize=10)
        plt.title('Efficient Frontier')
        plt.xlabel('Volatility')
        plt.ylabel('Return')
        plt.grid(True)
        return fig

    def plot_weights(self):
        eff = self.efficient_frontier()
        plt.stackplot(eff.index, eff.iloc[:,:-3].T, labels = eff.columns[:-3])
        plt.axvline(x=eff.loc[eff['Optimal'] == True].index[0], color='black', linestyle='--', label='Optimal Portfolio')
        plt.title('Asset Weights Along Efficient Frontier')
        plt.xlabel('Return')
        plt.ylabel('Weight')
        plt.legend()
        return plt