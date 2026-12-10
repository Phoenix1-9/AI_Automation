messages = [
    {"text": "کالا هنوز نرسیده", "category": "complaint"},
    {"text": "قیمت این محصول چنده؟", "category": "info"},
    {"text": "رمز عبورم کار نمیکنه", "category": "support"},
    {"text": "بسته آسیب دیده بود", "category": "complaint"},
    {"text": "ساعت کاری شما چیست؟", "category": "info"},
    {"text": "پیام بدون دسته"},
]

categories = {}

for msg in messages:
    category = msg.get("category", "unknown")
    if category in categories:
        categories[category] += 1
    else:
        categories[category] = 1


for category, number in categories.items():
    print(f"{category}: {number}")

shomare = 0
for txt in messages:
    if "؟" in txt["text"]:
        shomare += 1
print(shomare)

numbers = [3, 7, 3, 9, 7, 3]
listt = []

for n in numbers:
    adad = numbers.count(n)
    if adad > 1 and n not in listt:
        listt.append(n)


for nn in listt:
    print(f"{nn}: {numbers.count(nn)}")
