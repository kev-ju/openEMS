/*
*	Copyright (C) 2027 Kevin Juszczyk
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

/*
  Tests for the threads of Engine_ThreadPool: the caller of IterateTS() is the first of them, also
  after their number changed, none sleeps between two calls with little work between them, and an
  exception in a hook ends the program on the caller, too (the others would wait for it forever).

  Run through ctest, see test_engine_plan.cpp. Exits non-zero and prints "FAIL: ..." per failed check.
*/

#include "FDTD/engine.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/operator.h"
#include "tools/useful.h"

#include "ContinuousStructure.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

static int g_failures = 0;

static void Check(bool ok, const char* what, unsigned int threads)
{
	if (ok)
		return;
	std::cerr << "FAIL: " << what << " (" << threads << " threads)" << std::endl;
	++g_failures;
}

// Notes the thread and the number of its calls for each thread ID
struct Hook : public Engine_Extension
{
	Hook() : Engine_Extension(NULL) {}
	virtual void SetNumberOfThreads(int n) {ids.assign(n, std::thread::id()); calls.assign(n, 0);}
	virtual void DoPostCurrentUpdates(int threadID)
	{
		if (fail && (threadID==0))
			throw std::runtime_error("a hook failed");
		ids.at(threadID) = std::this_thread::get_id();
		++calls.at(threadID);
	}
	std::vector<std::thread::id> ids;
	std::vector<unsigned int> calls;
	bool fail = false;
};

// An engine without field updates
struct HookEngine : public Engine
{
	HookEngine(const Operator* op) : Engine(op), hook(new Hook()) {m_Eng_exts.push_back(hook);}
	virtual void UpdateVoltages(const Engine_Box&) {}
	virtual void UpdateCurrents(const Engine_Box&) {}
	Hook* hook;
};

int main()
{
	ContinuousStructure csx;
	for (int n=0; n<3; ++n)
		for (int i=0; i<10; ++i)
			csx.GetGrid()->AddDiscLine(n, i);
	std::unique_ptr<Operator> op(Operator::New(1));
	op->SetGeometryCSX(&csx);

	// 0 threads requested: one more after each interval while the speed increases, then one less
	HookEngine eng(op.get());
	const unsigned int most = std::min(AvailableThreads(), 3u);
	for (unsigned int i=1; i<=most+1; ++i)
	{
		const unsigned int threads = (i<=most) ? i : std::max(most, 2u)-1;
		eng.IterateTS(5);
		const std::set<std::thread::id> ids(eng.hook->ids.begin(), eng.hook->ids.end());
		Check(ids.size()==threads, "one thread per ID", threads);
		Check(eng.hook->ids[0]==std::this_thread::get_id(), "the caller is the first thread", threads);
		Check(eng.hook->calls==std::vector<unsigned int>(threads, 5), "a call per timestep", threads);
		eng.NextInterval((i<most) ? i : 0);
	}
#ifdef __linux__
	struct rusage before, after;
	getrusage(RUSAGE_SELF, &before);
	for (int i=0; i<1000; ++i)
	{
		eng.IterateTS(1);
		// 50 us of work, as the processing between two calls
		const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
		while (std::chrono::steady_clock::now() < end) {}
	}
	getrusage(RUSAGE_SELF, &after);
	Check(after.ru_nvcsw-before.ru_nvcsw<500, "no sleep between two calls", eng.hook->ids.size());
#endif

	std::set_terminate([]() {std::_Exit(g_failures);});
	eng.hook->fail = true;
	try {eng.IterateTS(1);} catch (const std::exception&) {}
	std::cerr << "FAIL: an exception in a hook left IterateTS()" << std::endl;
	std::_Exit(1);
}
