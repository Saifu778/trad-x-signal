import numpy as np
import pandas as pd
import talib
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class AdvancedAIModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.accuracy_scores = {}
        self.feature_importance = {}
        
    def calculate_advanced_indicators(self, df):
        """এডভান্সড টেকনিক্যাল ইন্ডিকেটর"""
        try:
            # Price-based indicators
            df['rsi_14'] = talib.RSI(df['Close'], timeperiod=14)
            df['rsi_21'] = talib.RSI(df['Close'], timeperiod=21)
            
            # MACD variations
            macd, macd_signal, macd_hist = talib.MACD(df['Close'])
            df['macd'] = macd
            df['macd_signal'] = macd_signal
            df['macd_hist'] = macd_hist
            
            # Bollinger Bands multiple timeframes
            df['bb_upper_20'], df['bb_middle_20'], df['bb_lower_20'] = talib.BBANDS(df['Close'], timeperiod=20)
            df['bb_upper_50'], df['bb_middle_50'], df['bb_lower_50'] = talib.BBANDS(df['Close'], timeperiod=50)
            
            # Stochastic
            df['stoch_k'], df['stoch_d'] = talib.STOCH(df['High'], df['Low'], df['Close'])
            df['stoch_rsi'] = talib.STOCHRSI(df['Close'])
            
            # Moving Averages
            for period in [5, 10, 20, 50, 100, 200]:
                df[f'sma_{period}'] = talib.SMA(df['Close'], timeperiod=period)
                df[f'ema_{period}'] = talib.EMA(df['Close'], timeperiod=period)
                df[f'wma_{period}'] = talib.WMA(df['Close'], timeperiod=period)
            
            # Price position relative to MAs
            for period in [20, 50, 100]:
                df[f'price_vs_sma_{period}'] = (df['Close'] - df[f'sma_{period}']) / df[f'sma_{period}'] * 100
            
            # Volatility indicators
            df['atr_14'] = talib.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['natr_14'] = talib.NATR(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['trange'] = talib.TRANGE(df['High'], df['Low'], df['Close'])
            
            # Momentum indicators
            df['adx'] = talib.ADX(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['adxr'] = talib.ADXR(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['cci'] = talib.CCI(df['High'], df['Low'], df['Close'], timeperiod=14)
            df['mfi'] = talib.MFI(df['High'], df['Low'], df['Close'], df['Volume'], timeperiod=14)
            df['willr'] = talib.WILLR(df['High'], df['Low'], df['Close'], timeperiod=14)
            
            # Volume indicators
            df['obv'] = talib.OBV(df['Close'], df['Volume'])
            df['ad'] = talib.AD(df['High'], df['Low'], df['Close'], df['Volume'])
            
            # Pattern recognition
            df['cdl_doji'] = talib.CDLDOJI(df['Open'], df['High'], df['Low'], df['Close'])
            df['cdl_hammer'] = talib.CDLHAMMER(df['Open'], df['High'], df['Low'], df['Close'])
            df['cdl_engulfing'] = talib.CDLENGULFING(df['Open'], df['High'], df['Low'], df['Close'])
            
            # Price action features
            df['body_size'] = (df['Close'] - df['Open']).abs() / df['Open']
            df['upper_shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['Open']
            df['lower_shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['Open']
            df['high_low_range'] = (df['High'] - df['Low']) / df['Open']
            
            # Trend strength
            df['trend_strength'] = df['adx'] / 100.0
            
            return df
            
        except Exception as e:
            print(f"Indicator calculation error: {e}")
            return df
    
    def create_target_variable(self, df, lookahead=5):
        """এডভান্সড টার্গেট ভেরিয়েবল ক্রিয়েশন"""
        # Price change percentage
        future_price = df['Close'].shift(-lookahead)
        price_change_pct = (future_price - df['Close']) / df['Close'] * 100
        
        # Volatility adjusted target
        volatility = df['Close'].pct_change().rolling(lookahead).std()
        
        # Create multi-class target
        conditions = [
            price_change_pct > (volatility * 2),  # Strong Buy
            price_change_pct > (volatility * 1),  # Buy
            price_change_pct < (-volatility * 1), # Sell
            price_change_pct < (-volatility * 2)  # Strong Sell
        ]
        
        choices = [3, 2, 1, 0]  # 3: STRONG_BUY, 2: BUY, 1: SELL, 0: STRONG_SELL
        
        df['target'] = np.select(conditions, choices, default=1)  # Default: HOLD
        
        return df
    
    def prepare_dataset(self, symbol, period="2y"):
        """হাই-কোয়ালিটি ডেটাসেট প্রিপারেশন"""
        try:
            # Get market data
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval="1h")  # 1-hour data for better signals
            
            if len(df) < 500:
                print(f"Insufficient data for {symbol}")
                return None, None
            
            # Calculate advanced indicators
            df = self.calculate_advanced_indicators(df)
            
            # Create target variable
            df = self.create_target_variable(df)
            
            # Feature selection
            feature_columns = [col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume', 'target']]
            
            # Remove highly correlated features
            corr_matrix = df[feature_columns].corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]
            feature_columns = [col for col in feature_columns if col not in to_drop]
            
            df = df.dropna()
            
            if len(df) < 300:
                return None, None
                
            return df[feature_columns], df['target']
            
        except Exception as e:
            print(f"Dataset preparation error for {symbol}: {e}")
            return None, None
    
    def train_ensemble_model(self, symbols):
        """এনসেম্বল মডেল ট্রেনিং"""
        all_features = []
        all_targets = []
        
        print("🔄 Collecting training data...")
        for symbol in symbols[:20]:  # Use first 20 symbols for training
            try:
                features, target = self.prepare_dataset(symbol)
                if features is not None and target is not None:
                    all_features.append(features)
                    all_targets.append(target)
                    print(f"✅ Added {symbol} - {len(features)} samples")
            except Exception as e:
                print(f"❌ Error with {symbol}: {e}")
                continue
        
        if not all_features:
            raise Exception("No training data available")
        
        # Combine all data
        X = pd.concat(all_features, ignore_index=True)
        y = pd.concat(all_targets, ignore_index=True)
        
        print(f"📊 Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Initialize models
        models = {
            'gbm': GradientBoostingClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            ),
            'rf': RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_split=5,
                random_state=42
            ),
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                probability=True,
                random_state=42
            ),
            'mlp': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                learning_rate='adaptive',
                max_iter=1000,
                random_state=42
            )
        }
        
        # Train and evaluate each model
        best_model = None
        best_score = 0
        
        for name, model in models.items():
            print(f"🔄 Training {name}...")
            
            # Scale features
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_scaled, y, cv=tscv, scoring='accuracy')
            mean_score = cv_scores.mean()
            
            print(f"📊 {name} CV Accuracy: {mean_score:.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            if mean_score > best_score:
                best_score = mean_score
                best_model = name
            
            # Train final model
            model.fit(X_scaled, y)
            self.models[name] = model
            self.scalers[name] = scaler
            self.accuracy_scores[name] = mean_score
        
        print(f"🎯 Best model: {best_model} with accuracy: {best_score:.4f}")
        
        # Save models
        for name, model in self.models.items():
            joblib.dump(model, f'{name}_model.pkl')
            joblib.dump(self.scalers[name], f'{name}_scaler.pkl')
        
        return best_score
    
    def generate_signal(self, symbol):
        """এনসেম্বল ভোটিং সহ সিগন্যাল জেনারেশন"""
        try:
            features, _ = self.prepare_dataset(symbol, "6mo")
            if features is None or len(features) < 1:
                return "NO_SIGNAL", 0.0, {}
            
            latest_features = features.iloc[-1:].values
            
            predictions = {}
            confidences = {}
            
            for name, model in self.models.items():
                scaler = self.scalers[name]
                features_scaled = scaler.transform(latest_features)
                
                # Prediction and probability
                pred = model.predict(features_scaled)[0]
                proba = model.predict_proba(features_scaled)[0]
                
                predictions[name] = pred
                confidences[name] = max(proba)
            
            # Ensemble voting
            final_prediction = max(set(predictions.values()), key=list(predictions.values()).count)
            avg_confidence = np.mean(list(confidences.values()))
            
            # Signal mapping
            signal_map = {
                3: "STRONG_BUY",
                2: "BUY", 
                1: "SELL",
                0: "STRONG_SELL"
            }
            
            signal = signal_map.get(final_prediction, "HOLD")
            
            # Additional analysis
            analysis = {
                'ensemble_vote': dict(predictions),
                'model_confidences': confidences,
                'avg_confidence': avg_confidence,
                'signal_strength': self.calculate_signal_strength(features.iloc[-1:])
            }
            
            return signal, avg_confidence, analysis
            
        except Exception as e:
            print(f"Signal generation error for {symbol}: {e}")
            return "ERROR", 0.0, {}
    
    def calculate_signal_strength(self, latest_data):
        """সিগন্যাল স্ট্রেন্থ ক্যালকুলেশন"""
        try:
            strength_score = 0
            
            # RSI based strength
            rsi = latest_data['rsi_14'].iloc[0]
            if (rsi < 30 or rsi > 70) and not pd.isna(rsi):
                strength_score += 25
            
            # Trend strength
            adx = latest_data['adx'].iloc[0]
            if adx > 25 and not pd.isna(adx):
                strength_score += 25
            
            # Volatility consideration
            atr_pct = latest_data['atr_14'].iloc[0] / latest_data['Close'].iloc[0]
            if atr_pct < 0.02:  # Low volatility
                strength_score += 20
            
            # Price position
            price_vs_sma = latest_data['price_vs_sma_50'].iloc[0]
            if abs(price_vs_sma) > 2:  # Significant deviation
                strength_score += 30
            
            return min(strength_score, 100)
            
        except:
            return 50