The first effect we observe across the problems is that mixing exploration into a campaign does help, and what it buys is a more accurate surrogate model.
The tradeoff between hypervolume and model accuracy is not even along the range of balances, because the first exploratory experiments come close to free and each further step buys less accuracy for more hypervolume.
On the Fe-Co-Ni problem, moving from exploitation only to a balance of 50\% exploration lowers NLPD by 0.39 nats and costs 0.010 of final hypervolume (Table~\ref{tab:outcomes}).
Moving from a balance of 75\% exploration to exploration only on the same problem costs 0.052 of final hypervolume and lowers NLPD no further (Table~\ref{tab:steps}).
The curves of the two alloy problems in Fig.~\ref{fig:balance}a and b have this shape, nearly flat at small balances and steep toward exploration only.
For a campaign that values both outcomes, the useful region is therefore the region of small balances, where much of the accuracy is gained and little of the hypervolume is lost.

That pattern has exceptions, and they mark where it is weakest.
Exploration only on the Fe-Co-Ni problem ends with an NLPD of 0.38, no lower than the 0.34 reached at a balance of 75\% exploration, and the difference is not distinguishable (Table~\ref{tab:outcomes}).
The synthetic problem moves the wrong way more clearly, with an NLPD of 0.89 at a balance of 25\% exploration against 0.50 at a balance of 12\% exploration, a distinguishable rise.
We suspect, without having tested it, that the first exception comes from how IVR places points.
IVR chooses points without regard to the measured values, so it does not gather them where the response changes fastest, and the few points that EHVI places in high-performing regions may repair the model there.
The second exception is less telling, because NLPD on the synthetic problem is dominated by a few compositions near the narrow peaks and varies widely between seeds, so its order between neighbouring balances is less reliable than on the alloy problems.