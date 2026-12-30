// Quick questions asked during the lecture, graded automatically.
//
// How it works: the app looks up the video's YouTube id here. If it finds an entry, it asks those questions and
// grades them. If not, it asks a few self-rating prompts instead (not graded).


export const QUESTION_BANK = {
  // 3Blue1Brown, "Backpropagation calculus" (Deep Learning, chapter 4).
  // Written from the official English captions; each question's time is after the passage it covers.
  tIeHLnjs5U8: {
    source: '3Blue1Brown, Backpropagation calculus',
    questions: [
      {
        t: 150,              // question appears at 2:30
        from: 25,            // relevant lecture content starts at 0:40
        to: 65,              // relevant lecture content ends at 1:00
        q: 'To keep things simple, what kind of network did the video start with?',
        options: [
          'One where each layer has a single neuron',
          'One with only two layers but many neurons in each',
          'A full image-recognition network with thousands of neurons',
          'One with no weights or biases',
        ],
        answer: 0,
      },
      {
        t: 280,              // question at 4:40
        from: 236,           // 3:56
        to: 267,             // 4:27
        q: 'What does the size of the cost’s sensitivity to the last activation depend on?',
        options: [
          'How far the network’s output is from the value we want',
          'How many layers the network has',
          'The number of training examples',
          'Which nonlinear function is used',
        ],
        answer: 0,
      },
      {
        t: 405,              // question at 6:45
        from: 366,           // 6:06
        to: 402,             // 6:42
        q: 'Why does the video keep track of the cost’s sensitivity to the previous layer’s activation, even though we can’t change it directly?',
        options: [
          'So the same chain-rule idea can be repeated backwards to earlier weights and biases',
          'Because we can change that activation directly to lower the cost',
          'Because the previous layer has no weights or biases of its own',
          'Because it replaces the need to compute derivatives of the weights',
        ],
        answer: 0,
      },
      {
        t: 550,              // question at 9:10
        from: 508,           // 8:37
        to: 540,             // 8:57
        q: 'With several neurons per layer, why must the sensitivity to a previous-layer activation add up several terms?',
        options: [
          'Because that neuron influences the cost through several different paths',
          'Because the cost is averaged over many training examples',
          'Because each layer has several biases',
          'Because the sigmoid function has several outputs',
        ],
        answer: 0,
      },
    ],
  },
  // 3Blue1Brown, "The determinant" (Essence of linear algebra, chapter 6), about 10 minutes.
  // Written from the official English captions. Each window covers the passage the question is about, and each
  // question appears at a gap between sentences, shortly after that passage.
  Ip3X9LOh2dk: {
    source: '3Blue1Brown, The determinant',
    questions: [
      {
        t: 86.5,             // 1:26, after "...j-hat moves over to 1, 1."
        from: 25,            // 0:25
        to: 78,              // 1:18, the 3-0-0-2 example ends with "scaled its area by a factor of 6"
        q: 'The first example scales i-hat by 3 and j-hat by 2. By what factor does it scale area?',
        options: ['6', '5', '3', '1'],
        answer: 0,
      },
      {
        t: 220.9,            // 3:41, the gap before "Okay, I need to confess..."
        from: 150,           // 2:30
        to: 220,             // 3:40, the determinant is defined, and 0 means space is squished
        q: 'What does a determinant of 0 tell you about a 2D transformation?',
        options: [
          'It squishes all of space onto a line or a single point',
          'It leaves every area unchanged',
          'It flips space over',
          'It doubles all areas',
        ],
        answer: 0,
      },
      {
        t: 317.4,            // 5:17, after "...meaning the determinant approaches 0."
        from: 245,           // 4:05
        to: 297,             // 4:57, the example with determinant negative 3
        q: 'For the matrix with columns 1, 1 and 2, negative 1, the video says the determinant is negative 3. What does the minus sign mean?',
        options: [
          'Space is flipped over, and areas are still scaled by a factor of 3',
          'Areas shrink by a factor of 3',
          'All of space is squished onto a line',
          'The area has become negative, so the matrix is invalid',
        ],
        answer: 0,
      },
      {
        t: 403.0,            // 6:43, after "...onto a single point."
        from: 335,           // 5:35
        to: 392,             // 6:32, three dimensions: the unit cube turns into a slanted shape
        q: 'In three dimensions, the unit cube gets warped into a slanted shape. What does the determinant equal?',
        options: [
          'The volume of that slanted shape',
          'The area of its biggest face',
          'The length of its longest edge',
          'The number of its corners',
        ],
        answer: 0,
      },
    ],
  },
};