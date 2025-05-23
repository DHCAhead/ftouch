from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def analyze_single_text(text):
    # 创建情感分析器对象
    analyzer = SentimentIntensityAnalyzer()
    # 进行情感分析
    sentiment_scores = analyzer.polarity_scores(text)
    # 根据复合得分判断情感倾向
    if sentiment_scores['compound'] >= 0.05:
        sentiment = '正面'
    elif sentiment_scores['compound'] <= -0.05:
        sentiment = '负面'
    else:
        sentiment = '中性'

    print(f"文本: {text}")
    print(f"积极得分: {sentiment_scores['pos']}")
    print(f"消极得分: {sentiment_scores['neg']}")
    print(f"中性得分: {sentiment_scores['neu']}")
    print(f"综合得分: {sentiment_scores['compound']}")
    print(f"情感倾向: {sentiment}")


def analyze_multiple_texts(texts):
    analyzer = SentimentIntensityAnalyzer()
    for text in texts:
        sentiment_scores = analyzer.polarity_scores(text)
        if sentiment_scores['compound'] >= 0.05:
            sentiment = '正面'
        elif sentiment_scores['compound'] <= -0.05:
            sentiment = '负面'
        else:
            sentiment = '中性'

        print(f"文本: {text}")
        print(f"积极得分: {sentiment_scores['pos']}")
        print(f"消极得分: {sentiment_scores['neg']}")
        print(f"中性得分: {sentiment_scores['neu']}")
        print(f"综合得分: {sentiment_scores['compound']}")
        print(f"情感倾向: {sentiment}")
        print("-" * 50)


if __name__ == "__main__":
    # 单条文本分析示例
    single_text = "这部电影太精彩了，我非常喜欢！"
    print("单条文本分析结果：")
    analyze_single_text(single_text)

    print("\n" + "=" * 50 + "\n")

    # 多条文本分析示例
    multiple_texts = [
        "这个餐厅的服务太差劲了，我再也不会来了。",
        "今天天气真好，适合出去散步。",
        "这本书一般般，没有特别吸引人的地方。"
    ]
    print("多条文本分析结果：")
    analyze_multiple_texts(multiple_texts)