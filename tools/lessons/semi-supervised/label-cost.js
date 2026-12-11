// Lesson for semi-supervised/label-cost: what a label costs (an ILLUSTRATION) and what it buys (real handwritten digits).
module.exports = {
  idea: `A label is a person's time, and unlabelled data costs almost nothing. This page counts the hours a labelling job takes, then shows what each extra label buys on real handwritten digits: the first labels help a lot, later ones help much less.`,
  why: `Most projects hold thousands of pictures, tickets or scans and only a few labels, because an expert has to write each label. If you ignore the cost, you can pay for labels that add almost nothing, or stop early and ship a weak model. Semi-supervised learning, the topic of this session, asks how to get more from the unlabelled data you already own.`,
  analogy: `You have 1,257 practice papers and an answer key for none of them. A teacher can mark them, but marking takes time, so you pay for a few. The first 10 marked papers show you your big mistakes. After 400 marked papers, one more tells you little that you did not already know. The unmarked papers are still on your desk, free to read, and you may learn from how they look.`,
  vocab: [
    [`Label`, `The answer a person writes for one example: the digit shown in an image, "billing" for a support ticket, "defaulted" for a loan.`],
    [`Labelled / unlabelled`, `A labelled example has its label. An unlabelled example has only its input, such as the picture. In practice unlabelled examples are the cheap ones.`],
    [`Oracle`, `The person (or process) that gives labels: a doctor, a lawyer, a clerk. The word comes from active learning, where the model asks the oracle for one more label.`],
    [`Pool`, `The examples you are allowed to label and train on. Here: 1,257 digit images. The 540 test images are kept apart and never train a model.`],
    [`Learning curve`, `A plot of test accuracy against the number of labels. It shows what each extra label buys.`],
    [`Diminishing returns`, `Each extra label adds less accuracy than the one before it. The curve rises fast, then flattens.`],
    [`Illustration`, `A calculation that shows the idea with numbers we assumed. The cost on this page is an illustration: nobody measured these minutes.`]],
  steps: [
    { h: `The problem: inputs are cheap, labels are not`, p: `A hospital stores 10,000 scans. Every scan is already a file on a disk, so the input costs nothing extra. The label ("healthy" or "needs a second look") needs a doctor to read the scan. Many real projects look like this: a lot of unlabelled data, a small budget for labels.` },
    { h: `The cost is plain arithmetic`, p: `<span class="eq">hours = items × minutes per item ÷ 60</span>. For 10,000 scans at 5 minutes each: 10,000 × 5 = 50,000 minutes = 833.3 hours. One person works 8 hours a day: 833.3 ÷ 8 = 104.2 working days. At 5 working days a week that is 20.8 weeks. At 21 working days a month it is 5.0 months. More labellers divide the time, if the work splits evenly.` },
    { h: `The minutes are our assumption`, p: `The page uses 0.5 minutes for a ticket, 5 for a scan and 30 for a contract. These are <b>assumptions</b>, not measurements of any hospital or law firm. That is why the card says ILLUSTRATION. For your own project, time a person on 20 real items with a stopwatch and use that number in the field "Your own".` },
    { h: `What a label buys: the learning curve`, p: `Now real data: the 1,797 handwritten digits of scikit-learn, 8 by 8 pixels. A logistic regression (C = 10) learns from n labelled images and is tested on 540 images it never saw. Each point is the mean of 30 random draws of the labelled set, with the same number of labels for each digit. 10 labels: 63.8%. 50 labels: 85.9%. 100 labels: 90.1%. 400 labels: 95.2%. All 1,257 labels: 96.5%.` },
    { h: `Diminishing returns`, p: `Look at the gain for each extra label. From 10 to 20 labels the accuracy rises 10.6 points: 1.06 points per label. From 200 to 400 it rises 2.0 points: 0.010 points per label, about 100 times less. From 400 to all 1,257 labels it rises 1.3 points for 857 labels. The curve is steep at the start and almost flat at the end.` },
    { h: `Put time on the curve`, p: `Say a person labels a digit in 20 seconds. 50 labels cost 16.7 minutes. 400 labels cost 2.2 hours. All 1,257 labels cost 7.0 hours. So going from 50 to 400 labels costs about 1.9 more hours for 9.2 points. Whether that is worth it depends on what a wrong prediction costs you. If a label took 5 minutes, as for a scan, the same 400 labels would cost 33 hours.` },
    { h: `What you still own: the unlabelled images`, p: `With 50 labels you also hold 1,207 images that nobody labelled. A supervised model ignores them. The next pages of this session ask whether they can stand in for some labels: by pseudo-labels (self-training), by a similarity graph (label spreading) or by choosing which labels to buy (active learning). They do not always help, and we will show a case where they hurt.` },
    { h: `Limits of what you see here`, p: `Single draws differ a lot from the mean: at 10 labels the sd over the 30 draws is 7.5 points. The model setting (C = 10) was chosen after looking at sweeps on the test set, so the accuracies are slightly optimistic. The digits are an easy problem with clean classes. Your data may need many more labels, or fewer.` }],
  example: {
    title: `10,000 medical scans, one doctor`,
    setup: `Assumptions (ours): 5 minutes a scan, 8 hours of labelling a day, 5 working days a week, 21 working days a month, one doctor. This is an ILLUSTRATION.`,
    table: { head: [`Step`, `Arithmetic`, `Result`], rows: [
      [`Minutes in all`, `10,000 × 5`, `50,000 minutes`],
      [`Hours`, `50,000 ÷ 60`, `833.3 hours`],
      [`Working days`, `833.3 ÷ 8`, `104.2 days`],
      [`Weeks`, `104.2 ÷ 5`, `20.8 weeks`],
      [`Months`, `104.2 ÷ 21`, `5.0 months`],
      [`With 5 doctors`, `104.2 ÷ 5`, `20.8 days: under 1 month`]] },
    walk: [
      `Minutes first: <span class="eq">10,000 × 5 = 50,000</span>. Hours second: <span class="eq">50,000 ÷ 60 = 833.3</span>. Dividing by 60 once, at the end, avoids mistakes.`,
      `Days: one person labels 8 hours a day, so <span class="eq">833.3 ÷ 8 = 104.2</span> working days.`,
      `Weeks and months are only the same days in bigger units: <span class="eq">104.2 ÷ 5 = 20.8</span> weeks, <span class="eq">104.2 ÷ 21 = 5.0</span> months.`,
      `Five doctors in parallel: <span class="eq">104.2 ÷ 5 = 20.8</span> working days, a little under one month. This assumes the work splits evenly, with no training time and no doctors checking each other. Real projects need both.`,
      `Change the 5 minutes to 10 and every number doubles: 1,666.7 hours, about 9.9 months. The time is proportional to the minutes per item.`],
    result: `One doctor needs about 5 months of full-time work for 10,000 scans at 5 minutes each. Five doctors need under a month, if the work divides evenly. The number is only as good as the 5 minutes.` },
  read: [
    [`Predict first`, `Pick one answer before you touch anything. The right answer is About 5 months.`],
    [`Number of items to label, Kind of item, Minutes to label one item`, `The job. Choose Support ticket (0.5 minutes), Medical scan (5) or Legal contract (30), or Your own and type the minutes.`],
    [`Labellers working in parallel, Hours of labelling per day`, `More labellers and longer days shorten the calendar time. The work is assumed to split evenly.`],
    [`Hours of labelling in all, Working days, Weeks (5 working days), In months or years`, `The cost in four units. A month is 21 working days and a year 250 working days: assumptions, not a project plan.`],
    [`Card "What labelling costs" with the ILLUSTRATION badge`, `The same job in words, and three bars that compare ticket, scan and contract. The badge reminds you that the minutes are ours.`],
    [`Labels you pay for`, `The slider stops only on the label counts that were measured: 10, 20, 30, 50, 100, 200, 400 and all 1,257. Between them the accuracy is not known, so the page does not guess.`],
    [`Seconds to label one digit image`, `Your assumed time per digit. It only changes the time shown, never the accuracy. Try 300 seconds to feel what a doctor's labels cost.`],
    [`Test accuracy (mean of 30 draws)`, `The mean accuracy on the 540 test images, with the standard deviation (sd) over 30 random labelled sets. At 1,257 labels there is one fit, so there is no sd.`],
    [`Gain from the previous measured count`, `Points gained and points per label compared with the previous stop. It falls as you add labels: that is diminishing returns.`],
    [`Learning-curve plot`, `Dots and line: the mean. Pale band: the mean plus or minus one sd. Star: the class setup of 5 labels per digit. Dashed horizontal line: all 1,257 labels. Dotted vertical line: the label count you chose on the slider.`],
    [`Grid of digit images`, `50 labelled images (star: a person wrote the digit) and 30 of the 1,207 unlabelled ones (grey, only the picture). Tick "Show what the unlabelled images really are" to see the true digits with a question mark.`]],
  experiments: [
    { do: `Leave everything at the start (10,000 items, Medical scan, 1 labeller, 8 hours a day) and read <i>THE JOB IN NUMBERS</i>.`, see: `<i>Hours of labelling in all</i> 833 hours, <i>Working days</i> 104 working days for one labeller, <i>Weeks (5 working days)</i> 20.8 weeks, <i>In months or years</i> 5.0 months.`, why: `10,000 × 5 minutes ÷ 60 = 833.3 hours, then ÷ 8 hours a day = 104.2 days. The predict box asked for this: about 5 months.` },
    { do: `Move <i>Labellers working in parallel</i> to 5.`, see: `<i>Working days</i> becomes 21 working days with 5 labellers, <i>Weeks (5 working days)</i> 4.2 weeks and <i>In months or years</i> under 1 month. <i>Hours of labelling in all</i> stays 833 hours.`, why: `The work is the same 833 hours, shared by five people: 104.2 ÷ 5 = 20.8 days. Parallel labellers shorten the calendar time, not the hours you pay for. The page assumes the work splits evenly.` },
    { do: `Put the labellers back to 1 and choose <i>Legal contract</i> in <i>Kind of item</i>.`, see: `<i>Hours of labelling in all</i> 5,000 hours, <i>Working days</i> 625 working days for one labeller, <i>Weeks (5 working days)</i> 125 weeks, <i>In months or years</i> 2.5 years.`, why: `30 minutes per item is 6 times the 5 minutes of a scan, so the time is 6 times larger: 833.3 × 6 = 5,000. The cost is proportional to the minutes per item.` },
    { do: `Choose <i>Medical scan</i> again. In <i>WHAT A LABEL BUYS</i> move <i>Labels you pay for</i> through the stops from 10 to 400 and read <i>Test accuracy</i> and <i>Gain from the previous measured count</i>.`, see: `Accuracy: 63.8%, 74.4%, 80.0%, 85.9%, 90.1%, 93.2%, 95.2%. The gain falls from +10.6 points for 10 more labels (1.06 points per label) to +2.0 points for 200 more labels (0.010 points per label).`, why: `Diminishing returns. The first labels teach the model the main shape of each digit. Later labels mostly repeat what it knows. Each number is a mean of 30 draws, so a single labelled set can be better or worse.` },
    { do: `With <i>Labels you pay for</i> at 50, type 300 in <i>Seconds to label one digit image</i>.`, see: `<i>Time to label them</i> says 4.2 hours at 300 s each, and <i>All 1,257 labels</i> says 96.5% after 104.8 hours. The accuracy of 85.9% does not change.`, why: `50 × 300 seconds = 15,000 seconds = 4.2 hours; 1,257 × 300 = 377,100 seconds = 104.8 hours. Seconds per label change the bill, never the accuracy.` },
    { do: `Set seconds back to 20, type 2 in <i>Or: hours you can spend labelling</i> and press <i>Move the slider there</i>.`, see: `The slider moves to 200 labels and <i>Test accuracy</i> reads 93.2% (sd 1.2%).`, why: `2 hours = 7,200 seconds, and at 20 seconds each that buys 360 labels. The largest measured count that fits is 200. The page does not invent a number for 360 labels, because it was not measured.` }],
  remember: [
    { tag: `Formula in words`, text: `Hours = items × minutes ÷ 60. Days = hours ÷ hours per day ÷ labellers. Do the division by 60 last.` },
    { tag: `Sanity check`, text: `Change the minutes per item by a factor and the whole bill changes by the same factor. If it does not, you made an arithmetic slip.` },
    { tag: `Picture`, text: `The learning curve is a hill that flattens: steep in the first 100 labels, nearly flat after 400.` },
    { tag: `Rule of thumb`, text: `Before buying more labels, compare the points per label at your current count with the cost of one label. When the gain is a hundredth of a point per label, think twice.` },
    { tag: `Trick`, text: `Never plan a labelling budget from a guessed time. Time a person on 20 real items first.` },
    { tag: `Link to code`, text: `In the code, <code>draw(rng, per)</code> takes <code>per</code> images from each digit, the same way the class does. The mean of 30 draws gives 0.8591 for 50 labels.` }],
  mistakes: [
    { wrong: `"5 months is what labelling 10,000 scans really costs."`, right: `It is arithmetic on our assumed 5 minutes a scan. A real project needs the real minutes, plus training, checking and disagreement between labellers.` },
    { wrong: `"Each label adds the same accuracy."`, right: `On the digits, the gain per label falls from 1.06 points (10 to 20 labels) to 0.010 points (200 to 400 labels).` },
    { wrong: `"With 75 labels the accuracy is halfway between the 50 and 100 label values."`, right: `Nobody measured 75 labels, so the page does not show a number. The slider stops only on measured counts.` },
    { wrong: `"The curve is the accuracy you will get with one random set of labels."`, right: `It is a mean of 30 draws. A single draw at 10 labels is typically about 7.5 points away from it (one sd).` },
    { wrong: `"Unlabelled data is useless because it has no labels."`, right: `It still shows how the inputs are spread. The next pages test when that helps. It does not always help.` }],
  code: [
    { title: `The cost of a labelling job`, py: `items, minutes, hours_per_day = 10000, 5, 8
hours = items * minutes / 60
days = hours / hours_per_day
print(round(hours, 1), "hours")
print(round(days, 1), "working days")
print(round(days / 5, 1), "weeks")
print(round(days / 21, 1), "months")`, out: `833.3 hours
104.2 working days
20.8 weeks
5.0 months`, walk: [
      [`items, minutes, hours_per_day = 10000, 5, 8`, `Three assumptions in one line: three names get three numbers. Change the 5 to your own stopwatch time.`],
      [`items * minutes / 60`, `Minutes in all, then divided by 60 to get hours. Python does * and / left to right, so the multiplication happens first.`],
      [`hours / hours_per_day`, `Hours of work divided by hours one person labels in a day gives working days.`],
      [`round(days / 5, 1)`, `Five working days make a week. <code>round(x, 1)</code> keeps one decimal, so the printout is stable.`],
      [`round(days / 21, 1)`, `A month is 21 working days on this page. That is an assumption, not a law.`]],
      tip: `Change <code>minutes</code> to 30 and run again: you get 5,000.0 hours.` },
    { title: `What labels buy: the learning curve on digits`, py: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
Xp, Xt, yp, yt = train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)
def draw(rng, per):
    return np.concatenate([rng.choice(np.where(yp == k)[0], per, replace=False) for k in range(10)])
for per in (1, 5, 40):
    acc = [LogisticRegression(C=10, max_iter=3000).fit(Xp[i], yp[i]).score(Xt, yt) for i in (draw(np.random.default_rng(s), per) for s in range(30))]
    print(per * 10, "labels", round(float(np.mean(acc)), 4))`, out: `10 labels 0.6378
50 labels 0.8591
400 labels 0.9515`, walk: [
      [`train_test_split(X / 16, y, test_size=0.3, stratify=y, random_state=12)`, `Splits 1,797 images into a pool of 1,257 and a test set of 540. <code>X / 16</code> scales the pixels from 0..16 to 0..1. <code>stratify=y</code> keeps the share of each digit equal in both parts. The test set never trains a model.`],
      [`draw(rng, per)`, `Takes <code>per</code> random pool images of each digit (0 to 9): that many labels per class. The first argument is a random generator, so the draw is repeatable.`],
      [`np.random.default_rng(s)`, `A random generator with seed <code>s</code>. Seeds 0 to 29 give 30 different labelled sets, the same 30 as the class.`],
      [`LogisticRegression(C=10, max_iter=3000).fit(Xp[i], yp[i])`, `Trains only on the labelled rows <code>i</code>. The other pool images are not used here: a supervised model ignores unlabelled data.`],
      [`.score(Xt, yt)`, `Accuracy on the 540 test images: the share of correct predictions.`],
      [`per * 10`, `10 digits times <code>per</code> labels each is the total number of labels: 10, 50 and 400.`]],
      tip: `Only 30 draws means the third decimal is not stable. The class table shows the same means with the sd: 63.8% ± 7.5%, 85.9% ± 2.5%, 95.2% ± 1.0%.` }],
  check: [
    { q: `On the digits, going from 10 to 20 labels adds 10.6 points, and going from 200 to 400 labels adds 2.0 points. What does this show?`, options: [`Diminishing returns: each extra label adds less, later on`, `Labels stop mattering after 100`, `The gain per label does not depend on how many labels you have`], answer: 0, why: `The first labels help most. 10.6 points for 10 labels is 1.06 points per label. 2.0 points for 200 labels is 0.010 points per label. Labels still help after 100; they just help less per label.` },
    { q: `A job has 6,000 contracts. One contract takes 30 minutes to label. One person labels 6 hours a day. How many working days does the job take?`, options: [`250`, `500`, `3,000`, `30,000`], answer: 1, why: `6,000 × 30 = 180,000 minutes. ÷ 60 = 3,000 hours. ÷ 6 hours a day = 500 working days. 3,000 is the hours, not the days.` },
    { q: `You double the minutes per scan from 5 to 10 and change nothing else. For 10,000 scans and one labeller, what happens to the time?`, options: [`It doubles, from 5.0 to about 9.9 months`, `It stays the same, because the scans are the same`, `It more than doubles, because doctors tire`], answer: 0, why: `The time is proportional to the minutes per item: 10,000 × 10 ÷ 60 = 1,666.7 hours, ÷ 8 = 208.3 days, ÷ 21 = 9.9 months. The page does not model tiredness; it is arithmetic on assumptions.` }],
  teachback: { prompt: `In two sentences, explain to a friend why a company with a million unlabelled scans may still be unable to train a good model, and what the learning curve on the digits tells you about how many labels to buy.`, model: `Labels need an expert's time, so the cost is items × minutes ÷ 60, and that can mean months of work. On the digits the curve rises fast over the first 100 labels (from 63.8% at 10 to 90.1% at 100) and then flattens, so you compare the points gained per label with the cost of a label before you buy more.` },
  cheat: `Labelling cost = items × minutes per item ÷ 60 hours, then ÷ hours per day ÷ labellers. The minutes are your own measurement, here only an illustration. On the real digits a supervised model reaches 63.8% with 10 labels, 85.9% with 50, 90.1% with 100 and 96.5% with all 1,257: diminishing returns. The unlabelled images are free, and the next pages ask when they help.`
};
